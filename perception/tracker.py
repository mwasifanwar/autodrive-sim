import numpy as np
from collections import deque

class ObjectTracker:
    def __init__(self, max_age: int = 10):
        self.max_age = max_age
        self.tracks = {}
        self.next_id = 0
    
    def update(self, detections: np.ndarray):
        for track_id in list(self.tracks.keys()):
            self.tracks[track_id]['age'] += 1
            if self.tracks[track_id]['age'] > self.max_age:
                del self.tracks[track_id]
        
        for detection in detections:
            bbox, class_id, confidence = detection
            
            matched = False
            for track_id, track in self.tracks.items():
                iou = self._calculate_iou(bbox, track['bbox'])
                if iou > 0.5:
                    self.tracks[track_id]['bbox'] = bbox
                    self.tracks[track_id]['age'] = 0
                    matched = True
                    break
            
            if not matched and confidence > 0.5:
                self.tracks[self.next_id] = {
                    'bbox': bbox,
                    'class_id': class_id,
                    'age': 0
                }
                self.next_id += 1
        
        return self.tracks
    
    def _calculate_iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0