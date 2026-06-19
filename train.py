"""
Training Script for TrashType Image Classification Benchmark
Supports: ResNet-50, EfficientNet-B0/B1/B2/B3, MobileNetV2, MobileNetV3-Small/Large,
          ShuffleNetV2, DenseNet-121, RegNetY-400MF
New features: cosine LR annealing, label smoothing, --suffix for checkpoint naming
Target edge device: Raspberry Pi 4B (4GB RAM, Cortex-A72 @ 1.5 GHz)
"""

import os
import argparse
import time
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


class TrashDataset(Dataset):
    """Custom Dataset for loading images from CSV split files"""
    
    def __init__(self, csv_path, transform=None):
        """
        Args:
            csv_path: Path to CSV file with columns [image_path, class_name, label_idx]
            transform: torchvision transforms to apply
        """
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = self.data.iloc[idx]['image_path']
        label = self.data.iloc[idx]['label_idx']
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_model(arch, num_classes=6, pretrained=True):
    """
    Load model architecture with pretrained weights.
    All EfficientNet and DenseNet models use torchvision (PyTorch CDN - fast, no HF Hub).

    Architectures:
      resnet50            - 23.5M params  (reference)
      efficientnet_b0     - 4.0M params   (baseline best: 92.63%)
      efficientnet_b1     - 7.8M params   (accuracy++)
      efficientnet_b2     - 9.2M params   (accuracy+++)
      efficientnet_b3     - 12.2M params  (accuracy++++)
      mobilenet_v2        - 3.4M params
      mobilenet_v3_small  - 2.5M params
      mobilenet_v3_large  - 5.4M params
      shufflenet_v2_x1_0  - 2.3M params
      densenet121         - 8.0M params   (dense connections, great for small datasets)
      regnety_400mf       - 4.3M params   (modern efficient CNN)
    """
    weights_map = {
        'resnet50':           models.ResNet50_Weights.IMAGENET1K_V1,
        'efficientnet_b0':    models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        'efficientnet_b1':    models.EfficientNet_B1_Weights.IMAGENET1K_V1,
        'efficientnet_b2':    models.EfficientNet_B2_Weights.IMAGENET1K_V1,
        'efficientnet_b3':    models.EfficientNet_B3_Weights.IMAGENET1K_V1,
        'mobilenet_v2':       models.MobileNet_V2_Weights.IMAGENET1K_V1,
        'mobilenet_v3_small': models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        'mobilenet_v3_large': models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        'shufflenet_v2_x1_0': models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
        'densenet121':        models.DenseNet121_Weights.IMAGENET1K_V1,
    }
    w = weights_map.get(arch) if pretrained else None

    if arch == 'resnet50':
        model = models.resnet50(weights=w)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif arch == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif arch == 'efficientnet_b1':
        model = models.efficientnet_b1(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif arch == 'efficientnet_b2':
        model = models.efficientnet_b2(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif arch == 'efficientnet_b3':
        model = models.efficientnet_b3(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif arch == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif arch == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=w)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    elif arch == 'mobilenet_v3_large':
        model = models.mobilenet_v3_large(weights=w)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    elif arch == 'shufflenet_v2_x1_0':
        model = models.shufflenet_v2_x1_0(weights=w)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif arch == 'densenet121':
        model = models.densenet121(weights=w)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    else:
        raise ValueError(f"Unknown arch: {arch}")

    return model

def train_one_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = TrashDataset(args.train_csv, transform=train_transform)
    val_dataset = TrashDataset(args.val_csv, transform=test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
    
    print(f"\nDataset loaded:")
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val:   {len(val_dataset)} images")
    
    # Load model
    model = get_model(args.arch, num_classes=6, pretrained=True)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {args.arch}")
    print(f"  Parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # LR Scheduler
    if args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        print(f"  Scheduler: CosineAnnealingLR (T_max={args.epochs}, eta_min=1e-6)")
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        print(f"  Scheduler: StepLR (step=10, gamma=0.1)")
    else:
        scheduler = None
        print(f"  Scheduler: None (fixed LR={args.lr})")

    if args.label_smoothing > 0:
        print(f"  Label smoothing: {args.label_smoothing}")

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    # Training loop
    best_val_acc = 0.0
    suffix = f"_{args.suffix}" if args.suffix else "_baseline"
    checkpoint_path = os.path.join(args.checkpoint_dir, f"{args.arch}{suffix}.pth")
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print("-" * 70)
    
    for epoch in range(args.epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Step scheduler after each epoch
        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = args.lr

        epoch_time = time.time() - start_time

        print(f"Epoch [{epoch+1}/{args.epochs}] ({epoch_time:.1f}s) | LR: {current_lr:.2e}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'arch': args.arch
            }, checkpoint_path)
            print(f"  [BEST] Checkpoint saved: {checkpoint_path}")

        print("-" * 70)
    
    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TrashType classification model")
    
    # Data arguments
    parser.add_argument('--train_csv', type=str, default='data_splits/train.csv',
                        help='Path to training CSV file')
    parser.add_argument('--val_csv', type=str, default='data_splits/val.csv',
                        help='Path to validation CSV file')
    
    # Model arguments
    parser.add_argument('--arch', type=str, required=True,
                        choices=['resnet50',
                                 'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'efficientnet_b3',
                                 'mobilenet_v2', 'mobilenet_v3_small', 'mobilenet_v3_large',
                                 'shufflenet_v2_x1_0', 'densenet121', 'regnety_400mf'],
                        help='Model architecture')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for AdamW optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'none'],
                        help='LR scheduler (default: cosine)')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing epsilon (default: 0.1, 0=off)')
    parser.add_argument('--suffix', type=str, default='',
                        help='Checkpoint filename suffix (e.g. "cosine" → efficientnet_b0_cosine.pth)')
    
    # Output arguments
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save model checkpoints')
    
    args = parser.parse_args()
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    main(args)
