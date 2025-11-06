import torch
import torch.nn as nn
import numpy as np

class ObjectDetector(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.num_classes = num_classes
        
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.bbox_head = nn.Sequential(
            nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 4)
        )
        
        self.class_head = nn.Sequential(
            nn.Linear(128 * 28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        features = self.backbone(x)
        features = features.view(batch_size, -1)
        
        bboxes = torch.sigmoid(self.bbox_head(features))
        classes = torch.softmax(self.class_head(features), dim=1)
        
        return bboxes, classes