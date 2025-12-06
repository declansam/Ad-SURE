"""
Neural network models for privacy-preserving image classification. Includes
    - Encoders
    - Salted Transformations
    - Classifiers
    - Attack Models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np


class PrivacyPreservingEncoder(nn.Module):
    """
    Extracts features from images using pretrained ResNet backbone.
    
    Args:
        backbone (str): ResNet architecture ('resnet18' or 'resnet50')
        feature_dim (int): Output feature dimension
        dropout (float): Dropout rate for regularization
    
    Returns:
        encoded features (tensor): Encoded feature representations
    """
    
    def __init__(self, backbone='resnet50', feature_dim=512, dropout=0.5):
        super().__init__()
        
        if backbone == 'resnet18':
            resnet = models.resnet18(weights='IMAGENET1K_V1')
            backbone_dim = 512
        elif backbone == 'resnet50':
            resnet = models.resnet50(weights='IMAGENET1K_V1')
            backbone_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.encoder = nn.Sequential(
            nn.Linear(backbone_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        """
        Forward pass through the encoder
        """
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        return self.encoder(features)


class SaltedTransformation(nn.Module):
    """
    Applies user-specific salted transformation to features.
    
    Args:
        input_dim (int): Input feature dimension
        hidden_dim (int): Hidden layer dimension
        dropout (float): Dropout rate
    
    Returns:
        transformed features (tensor): User-specific transformed features
    """
    
    def __init__(self, input_dim, hidden_dim=256, dropout=0.4):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
            nn.Tanh()
        )
        
    def forward(self, e, user_salt=None):
        """
        Forward pass with optional user salt.
        
        Args:
            e (tensor): Input features
            user_salt (tensor, optional): User-specific salt
        
        Returns:
            tensor: Transformed features
        """
        e_salted = e + user_salt if user_salt is not None else e
        return self.transform(e_salted)


class AggressivePrivacyProjection:
    """
    Applies random projection with noise and quantization for privacy.
    
    Args:
        input_dim (int): Input feature dimension
        output_dim (int): Output projected dimension
        noise_std (float): Standard deviation of added noise
        num_bits (int): Number of bits for quantization
        seed (int): Random seed for reproducible projections
    
    Returns:
        projected features (tensor): Privacy-preserving projected features
    """
    
    def __init__(self, input_dim, output_dim, noise_std=0.5, num_bits=4, seed=42):
        np.random.seed(seed)
        self.R = torch.FloatTensor(
            np.random.randn(output_dim, input_dim) / np.sqrt(output_dim)
        )
        self.noise_std = noise_std
        self.num_levels = 2 ** num_bits
        
    def project(self, z, training=True):
        """
        Apply privacy-preserving projection.
        
        Args:
            z (tensor): Input features to project
            training (bool): Whether in training mode (affects noise application)
        
        Returns:
            tensor: Projected and privacy-preserved features
        """
        self.R = self.R.to(z.device)
        z_proj = torch.matmul(z, self.R.T)
        
        # Add noise during training
        if training and self.noise_std > 0:
            z_proj = z_proj + torch.randn_like(z_proj) * self.noise_std
        
        # Quantization
        z_min = z_proj.min(dim=1, keepdim=True)[0]
        z_max = z_proj.max(dim=1, keepdim=True)[0]
        z_normalized = (z_proj - z_min) / (z_max - z_min + 1e-8)
        z_quantized = torch.round(z_normalized * (self.num_levels - 1))
        z_proj_quant = (z_quantized / (self.num_levels - 1)) * (z_max - z_min) + z_min
        
        # Straight-through estimator for gradients
        if training:
            z_proj = z_proj_quant + (z_proj - z_proj.detach())
        else:
            z_proj = z_proj_quant
        
        return torch.tanh(z_proj)


class TaskClassifier(nn.Module):
    """
    Classifies task labels from projected features.
    
    Args:
        input_dim (int): Input feature dimension
        num_classes (int): Number of task classes
        dropout (float): Dropout rate
    
    Returns:
        class predictions (tensor): Task classification logits
    """
    
    def __init__(self, input_dim, num_classes, dropout=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, z):
        """
        Forward pass through task classifier
        """
        return self.classifier(z)


class IdentityClassifier(nn.Module):
    """
    Attempts to classify user identity from features (adversarial component).
    
    Args:
        input_dim (int): Input feature dimension
        num_identities (int): Number of user identities
        dropout (float): Dropout rate
    
    Returns:
        identity predictions (tensor): User identity classification logits
    """
    
    def __init__(self, input_dim, num_identities, dropout=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_identities)
        )
        
    def forward(self, e):
        """
        Forward pass through identity classifier
        """
        return self.classifier(e)


class InversionAttackNetwork(nn.Module):
    """
    Attempts to reconstruct original images from hashed features.
    
    Args:
        input_dim (int): Input feature dimension
        image_shape (tuple): Target image shape (C, H, W)
        dropout (float): Dropout rate
    
    Returns:
        reconstructed images (tensor): Attempted image reconstructions
    """
    
    def __init__(self, input_dim, image_shape=(3, 224, 224), dropout=0.2):
        super().__init__()
        self.image_shape = image_shape
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2048, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4096, 8192),
            nn.BatchNorm1d(8192),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(8192, np.prod(image_shape)),
            nn.Tanh()
        )
        
    def forward(self, z):
        """
        Forward pass through inversion attack network
        """
        reconstructed = self.decoder(z)
        return reconstructed.view(-1, *self.image_shape)