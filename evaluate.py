"""
Evaluation Script for TrashType Image Classification
Generates confusion matrices and classification reports
"""

import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import timm
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

class TrashDataset(Dataset):
    """Custom Dataset for loading images from CSV split files"""
    
    def __init__(self, csv_path, transform=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = self.data.iloc[idx]['image_path']
        label = self.data.iloc[idx]['label_idx']
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_model(arch, num_classes=6):
    """Load model architecture"""
    if arch == 'resnet50':
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
    elif arch == 'efficientnet_b0':
        model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=num_classes)
        
    elif arch == 'vit_b_16':
        model = models.vit_b_16(pretrained=False)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    
    return model

def evaluate_model(model, dataloader, device, class_names):
    """
    Evaluate model and return predictions and ground truth
    
    Returns:
        y_true: Ground truth labels
        y_pred: Predicted labels
        accuracy: Overall accuracy
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    accuracy = 100. * (y_true == y_pred).sum() / len(y_true)
    
    return y_true, y_pred, accuracy

def plot_confusion_matrix(y_true, y_pred, class_names, model_name, accuracy, save_path):
    """
    Plot and save confusion matrix
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        model_name: Model name for title
        accuracy: Overall accuracy
        save_path: Path to save figure
    """
    # Compute confusion matrix (normalized)
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create figure
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title(f'Confusion Matrix - {model_name}\nAccuracy: {accuracy:.2f}%', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    plt.close()

def save_classification_report(y_true, y_pred, class_names, model_name, accuracy, save_path):
    """
    Generate and save classification report
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        model_name: Model name
        accuracy: Overall accuracy
        save_path: Path to save report
    """
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    
    with open(save_path, 'w') as f:
        f.write(f"Classification Report - {model_name}\n")
        f.write(f"Overall Accuracy: {accuracy:.2f}%\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)
    
    print(f"Classification report saved to: {save_path}")

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get class names from test CSV
    test_data = pd.read_csv(args.test_csv)
    class_names = sorted(test_data['class_name'].unique())
    print(f"\nClasses: {class_names}")
    
    # Data transform
    if args.use_norm:
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
    
    # Load dataset
    test_dataset = TrashDataset(args.test_csv, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    print(f"Test set: {len(test_dataset)} images")
    
    # Load model
    model = get_model(args.arch, num_classes=len(class_names))
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"\nLoaded checkpoint: {args.checkpoint}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Checkpoint val accuracy: {checkpoint['val_acc']:.2f}%")
    
    # Evaluate
    print("\nEvaluating model...")
    y_true, y_pred, accuracy = evaluate_model(model, test_loader, device, class_names)
    
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    
    # Extract model name from checkpoint path
    model_name = os.path.basename(args.checkpoint).replace('.pth', '')
    
    # Plot confusion matrix
    cm_path = os.path.join(args.plot_dir, f"confusion_matrix_{model_name}.png")
    plot_confusion_matrix(y_true, y_pred, class_names, model_name, accuracy, cm_path)
    
    # Save classification report
    report_path = os.path.join(args.report_dir, f"classification_report_{model_name}.txt")
    save_classification_report(y_true, y_pred, class_names, model_name, accuracy, report_path)
    
    print("\n[SUCCESS] Evaluation completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TrashType classification model")
    
    # Data arguments
    parser.add_argument('--test_csv', type=str, default='data_splits/test.csv',
                        help='Path to test CSV file')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--arch', type=str, required=True,
                        choices=['resnet50', 'efficientnet_b0', 'vit_b_16'],
                        help='Model architecture')
    parser.add_argument('--use_norm', action='store_true',
                        help='Use ImageNet normalization (required for models trained with normalization)')
    
    # Evaluation arguments
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    
    # Output arguments
    parser.add_argument('--plot_dir', type=str, default='plots',
                        help='Directory to save confusion matrix plots')
    parser.add_argument('--report_dir', type=str, default='research_docs/reports',
                        help='Directory to save classification reports')
    
    args = parser.parse_args()
    
    # Create output directories
    os.makedirs(args.plot_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)
    
    main(args)
