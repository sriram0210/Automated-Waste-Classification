"""
Quick evaluation script for Focal Loss model
Uses same model loading as training script
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
from PIL import Image
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

class WasteDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.classes = sorted(self.data['class_name'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = Path(row['image_path'])
        image = Image.open(img_path).convert('RGB')
        label = self.class_to_idx[row['class_name']]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load test data
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = WasteDataset('data_splits/test.csv', transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

classes = test_dataset.classes
num_classes = len(classes)

print(f"\nClasses: {classes}")
print(f"Test set: {len(test_dataset)} images")

# Load model
model = models.efficientnet_b0(pretrained=False)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
model = model.to(device)

# Load checkpoint
checkpoint = torch.load('checkpoints/efficientnet_b0_focal_loss.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"\nLoaded checkpoint from epoch {checkpoint['epoch']}")
print(f"Validation accuracy: {checkpoint['val_acc']:.2f}%")

# Evaluate
all_preds = []
all_labels = []

print("\nEvaluating...")
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Calculate accuracy
accuracy = accuracy_score(all_labels, all_preds)

print(f"\n{'='*70}")
print(f"Test Accuracy: {accuracy*100:.2f}%")
print(f"{'='*70}")

# Classification report
report = classification_report(all_labels, all_preds, target_names=classes, digits=4)
print("\nClassification Report:")
print(report)

# Save report
report_path = "research_docs/reports/classification_report_efficientnet_b0_focal_loss.txt"
Path("research_docs/reports").mkdir(parents=True, exist_ok=True)

with open(report_path, 'w') as f:
    f.write(f"Classification Report - EfficientNet-B0 with Focal Loss\n")
    f.write(f"Overall Accuracy: {accuracy*100:.2f}%\n")
    f.write(f"{'='*70}\n\n")
    f.write(report)

print(f"\nClassification report saved to: {report_path}")

# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=classes, yticklabels=classes)
plt.title(f'Confusion Matrix - EfficientNet-B0 with Focal Loss\nAccuracy: {accuracy*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()

cm_path = "plots/confusion_matrix_efficientnet_b0_focal_loss.png"
Path("plots").mkdir(exist_ok=True)
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
print(f"Confusion matrix saved to: {cm_path}")

print("\n[SUCCESS] Evaluation completed!")
