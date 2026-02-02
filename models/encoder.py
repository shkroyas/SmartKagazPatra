import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Optional
import einops

class HandwritingAwareEncoder(nn.Module):
    """Visual encoder with high-resolution feature preservation for handwritten text"""
    
    def __init__(self, 
                 backbone: str = 'convnext_tiny',
                 pretrained: bool = True,
                 output_channels: int = 512,
                 freeze_backbone: bool = False):
        super().__init__()
        
        self.backbone_name = backbone
        self.output_channels = output_channels
        
        # Load backbone
        if backbone == 'resnet50':
            backbone_model = models.resnet50(pretrained=pretrained)
            # Remove the last two layers (avgpool and fc)
            self.feature_extractor = nn.Sequential(*list(backbone_model.children())[:-2])
            in_channels = 2048  # ResNet50 feature dimension
        elif backbone == 'convnext_tiny':
            backbone_model = models.convnext_tiny(pretrained=pretrained)
            self.feature_extractor = backbone_model.features
            in_channels = 768  # ConvNeXt-Tiny feature dimension
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        
        # Feature projection layer
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, output_channels, kernel_size=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )
        
        # Stroke enhancement module
        self.stroke_enhancer = nn.Sequential(
            nn.Conv2d(output_channels, output_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels // 2, output_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # Adaptive pooling to control output size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((None, None))  # Keep spatial dimensions
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder
        Args:
            x: Input image tensor of shape (B, 3, H, W)
        Returns:
            features: Feature maps of shape (B, C, H', W')
        """
        # Extract features from backbone
        features = self.feature_extractor(x)
        
        # Project to desired channel dimension
        features = self.projection(features)
        
        # Enhance stroke features
        stroke_weights = self.stroke_enhancer(features)
        features = features * stroke_weights + features
        
        # Adaptive pooling to maintain reasonable spatial dimensions
        # We want to keep height around 8-16 pixels for readability
        b, c, h, w = features.shape
        target_height = max(8, h // 8)  # Reduce height by factor of 8, min 8
        if h != target_height:
            features = nn.functional.interpolate(
                features, size=(target_height, w), mode='bilinear', align_corners=False
            )
        
        return features