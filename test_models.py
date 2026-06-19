"""Quick diagnostic: verify each model loads and forward-passes correctly."""
import torch
import torch.nn as nn
from torchvision import models

def test_model(name, fn):
    print(f"Testing {name}...", end=" ", flush=True)
    try:
        model = fn()
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 6), f"Bad output shape: {out.shape}"
        params = sum(p.numel() for p in model.parameters())
        print(f"OK  ({params/1e6:.1f}M params, output={out.shape})")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        return False

def make_effb0():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 6)
    return m

def make_effb1():
    m = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 6)
    return m

def make_effb2():
    m = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 6)
    return m

def make_densenet():
    m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    m.classifier = nn.Linear(m.classifier.in_features, 6)
    return m

results = {}
results['efficientnet_b0'] = test_model('EfficientNet-B0', make_effb0)
results['efficientnet_b1'] = test_model('EfficientNet-B1', make_effb1)
results['efficientnet_b2'] = test_model('EfficientNet-B2', make_effb2)
results['densenet121']     = test_model('DenseNet-121',    make_densenet)

print("\n--- SUMMARY ---")
for k, v in results.items():
    print(f"  {k:25s}: {'PASS' if v else 'FAIL'}")
