import cv2
import numpy as np
import torch
import torch.nn as nn

class LaneDetection(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 4, 1)  # 4 channels for left, right lanes
        )
    
    def forward(self, x):
        return torch.sigmoid(self.backbone(x))
    
    def detect_lanes(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        image_tensor = torch.FloatTensor(image).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            output = self.forward(image_tensor)
        
        output_np = output.squeeze().cpu().numpy()
        
        left_lane = output_np[0] > 0.5
        right_lane = output_np[1] > 0.5
        
        return left_lane, right_lane