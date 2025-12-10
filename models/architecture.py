#!/usr/bin/env python3
"""Custom CNN architecture for house photo classification"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HousePhotoClassifier(nn.Module):
    """
    Custom CNN for binary classification of house photos.
    
    Architecture:
    - 4 convolutional blocks with increasing complexity (32->64->128->256)
    - Batch normalization for training stability
    - Dropout for regularization (prevent overfitting on small dataset)
    - Global average pooling to handle varying image sizes
    - Dense layers with strong regularization
    
    Input: RGB images (3 channels), any size (will be resized to 224x224)
    Output: Binary classification (valid=1, invalid=0) with confidence score
    """
    
    def __init__(self, dropout_rate=0.5):
        super(HousePhotoClassifier, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3a = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3a = nn.BatchNorm2d(128)
        self.conv3b = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.bn3b = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv4a = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.bn4a = nn.BatchNorm2d(256)
        self.conv4b = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.bn4b = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc1 = nn.Linear(256, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn_fc2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        """Forward pass through network"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        x = self.conv3a(x)
        x = self.bn3a(x)
        x = F.relu(x)
        x = self.conv3b(x)
        x = self.bn3b(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        x = self.conv4a(x)
        x = self.bn4a(x)
        x = F.relu(x)
        x = self.conv4b(x)
        x = self.bn4b(x)
        x = F.relu(x)
        x = self.pool4(x)
        
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = torch.sigmoid(x)
        
        return x
    
    def predict(self, x, threshold=0.5):
        """Make predictions with class labels"""
        self.eval()
        with torch.no_grad():
            probs = self.forward(x)
            preds = (probs > threshold).float()
        return preds, probs
    
    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),
            'architecture': 'Custom CNN',
            'layers': '4 conv blocks + 3 FC layers'
        }


def create_model(dropout_rate=0.5, device='cuda'):
    """Create and initialize the model"""
    if device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda:0')
        torch.cuda.set_device(0)
        print(f"Using GPU 0: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    model = HousePhotoClassifier(dropout_rate=dropout_rate)
    model = model.to(device)
    
    info = model.get_model_info()
    print(f"\nModel Architecture:")
    print(f"   Total parameters: {info['total_parameters']:,}")
    print(f"   Trainable parameters: {info['trainable_parameters']:,}")
    print(f"   Model size: {info['model_size_mb']:.2f} MB")
    print(f"   Architecture: {info['architecture']}")
    print(f"   Layers: {info['layers']}")
    
    return model, device


if __name__ == "__main__":
    print("="*60)
    print("HARDWARE CHECK")
    print("="*60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print("="*60)
    
    print("\nTesting HousePhotoClassifier architecture...")
    
    model, device = create_model(dropout_rate=0.5)
    
    print("\nTesting forward pass...")
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224).to(device)
    
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values (should be 0-1): {output.squeeze().cpu().detach().numpy()}")
    
    preds, probs = model.predict(dummy_input)
    print(f"\nPredictions: {preds.squeeze().cpu().numpy()}")
    print(f"Probabilities: {probs.squeeze().cpu().numpy()}")
    
    print("\nModel architecture test passed!")
