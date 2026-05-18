import torch
import torch.nn as nn
from torchvision import models

class MobileNetV3Encoder(nn.Module):
    def __init__(self, feature_dim=1024):
        super(MobileNetV3Encoder, self).__init__()
        
        # Load the pre-trained Google brain
        self.backbone = models.mobilenet_v3_small(weights='DEFAULT')
        
        # "Freeze" the eyes
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Remove the classification head
        self.backbone.classifier = nn.Identity()
        
        # The Bridge: Map 576 -> 1024 features
        self.fc = nn.Linear(576, feature_dim)

    def forward(self, x):
        # Process the image and return the 1,024 features
        x = self.backbone(x)
        return self.fc(x)
