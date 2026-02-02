#!/usr/bin/env python3
"""Quick GPU test for the model"""
import torch
from models.dan import SegmentationFreeDAN

print("="*60)
print("GPU TEST")
print("="*60)

# Check CUDA
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Create model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nDevice: {device}")

model = SegmentationFreeDAN(
    vocab_size=91,
    encoder_backbone='convnext_tiny',
    encoder_pretrained=False,
)
print(f"Model created")

# Move to GPU
model.to(device)
print(f"Model moved to: {next(model.parameters()).device}")

# Test forward pass
batch_size = 2
images = torch.randn(batch_size, 3, 64, 1024).to(device)
sequences = torch.randint(0, 91, (batch_size, 100)).to(device)
print(f"\nInput images device: {images.device}")
print(f"Input sequences device: {sequences.device}")

print("\nRunning forward pass...")
with torch.no_grad():
    output = model(images, sequences)
print(f"Output device: {output.device}")
print(f"Output shape: {output.shape}")

# Check GPU memory
if torch.cuda.is_available():
    print(f"\nGPU memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    print(f"GPU memory cached: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")

print("\n✅ GPU test passed!")
