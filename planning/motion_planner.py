import numpy as np
from scipy.interpolate import CubicSpline
from typing import List, Tuple

class MotionPlanner:
    def __init__(self):
        self.max_acceleration = 5.0
        self.max_deceleration = -8.0
        self.max_jerk = 10.0
        
    def generate_speed_profile(self, path: List[Tuple[float, float]], 
                             current_speed: float, target_speed: float,
                             curvature_limits: List[float]) -> List[float]:
        n_points = len(path)
        speeds = [current_speed] * n_points
        
        for i in range(1, n_points):
            max_speed_curve = self._calculate_max_speed(curvature_limits[i])
            max_speed_accel = speeds[i-1] + self.max_acceleration * 0.1
            
            target_speed = min(max_speed_curve, max_speed_accel, target_speed)
            speeds[i] = target_speed
        
        return speeds
    
    def _calculate_max_speed(self, curvature: float) -> float:
        if abs(curvature) < 1e-6:
            return 30.0
        
        max_lateral_accel = 3.0
        return min(30.0, np.sqrt(max_lateral_accel / abs(curvature)))
    
    def smooth_path(self, path: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if len(path) < 3:
            return path
        
        x = [p[0] for p in path]
        y = [p[1] for p in path]
        
        t = np.arange(len(path))
        cs_x = CubicSpline(t, x)
        cs_y = CubicSpline(t, y)
        
        t_smooth = np.linspace(0, len(path)-1, len(path)*2)
        x_smooth = cs_x(t_smooth)
        y_smooth = cs_y(t_smooth)
        
        return list(zip(x_smooth, y_smooth))
