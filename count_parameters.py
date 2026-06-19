"""
Model Parameter Counter
Counts trainable and total parameters for each architecture
"""

import torch
import torchvision.models as models

def count_parameters(model, model_name):
    """Count parameters in a model"""
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    
    # Count parameters by layer type
    conv_params = 0
    linear_params = 0
    bn_params = 0
    other_params = 0
    
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            conv_params += sum(p.numel() for p in module.parameters())
        elif isinstance(module, torch.nn.Linear):
            linear_params += sum(p.numel() for p in module.parameters())
        elif isinstance(module, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
            bn_params += sum(p.numel() for p in module.parameters())
    
    other_params = total_params - (conv_params + linear_params + bn_params)
    
    print(f"\n{'='*70}")
    print(f"Model: {model_name}")
    print(f"{'='*70}")
    print(f"Total Parameters:      {total_params:,}")
    print(f"Trainable Parameters:  {trainable_params:,}")
    print(f"Non-trainable:         {total_params - trainable_params:,}")
    print(f"\nParameter Breakdown:")
    print(f"  Convolutional layers: {conv_params:,} ({conv_params/total_params*100:.1f}%)")
    print(f"  Linear layers:        {linear_params:,} ({linear_params/total_params*100:.1f}%)")
    print(f"  Normalization layers: {bn_params:,} ({bn_params/total_params*100:.1f}%)")
    print(f"  Other:                {other_params:,} ({other_params/total_params*100:.1f}%)")
    print(f"\nModel Size Estimate:   {total_params * 4 / (1024**2):.1f} MB (FP32)")
    print(f"{'='*70}")
    
    return total_params, trainable_params


def main():
    """Count parameters for all models in our benchmark"""
    
    print("\n" + "="*70)
    print("DEEP LEARNING BENCHMARK - PARAMETER COUNT")
    print("="*70)
    
    # 1. ResNet-50
    print("\n[1/3] Loading ResNet-50...")
    resnet = models.resnet50(pretrained=False)
    # Modify final layer for 6 classes
    resnet.fc = torch.nn.Linear(resnet.fc.in_features, 6)
    count_parameters(resnet, "ResNet-50")
    
    # 2. EfficientNet-B0
    print("\n[2/3] Loading EfficientNet-B0...")
    efficientnet = models.efficientnet_b0(pretrained=False)
    # Modify final layer for 6 classes
    efficientnet.classifier[1] = torch.nn.Linear(efficientnet.classifier[1].in_features, 6)
    count_parameters(efficientnet, "EfficientNet-B0")
    
    # 3. ViT-B/16
    print("\n[3/3] Loading ViT-B/16...")
    vit = models.vit_b_16(pretrained=False)
    # Modify final layer for 6 classes
    vit.heads.head = torch.nn.Linear(vit.heads.head.in_features, 6)
    count_parameters(vit, "ViT-B/16")
    
    # Summary comparison
    print("\n" + "="*70)
    print("SUMMARY COMPARISON")
    print("="*70)
    print(f"{'Model':<20} {'Parameters':<15} {'Size (MB)':<12} {'Efficiency*'}")
    print("-"*70)
    
    models_data = [
        ("ResNet-50", 23520326, 87.37),
        ("EfficientNet-B0", 4015234, 91.58),
        ("ViT-B/16", 85803270, 61.58)
    ]
    
    for name, params, accuracy in models_data:
        size_mb = params * 4 / (1024**2)
        efficiency = accuracy / (params / 1e6)  # Accuracy per million parameters
        print(f"{name:<20} {params:>13,}  {size_mb:>10.1f}  {efficiency:>10.2f}")
    
    print("-"*70)
    print("*Efficiency = Accuracy / (Parameters in millions)")
    print("\nKey Insight: EfficientNet-B0 has best efficiency (22.8 acc/M params)")
    print("="*70)


if __name__ == "__main__":
    main()
