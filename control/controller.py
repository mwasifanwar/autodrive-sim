import numpy as np

class VehicleController:
    def __init__(self):
        self.steering_pid = PIDController(0.1, 0.01, 0.05)
        self.speed_pid = PIDController(0.5, 0.1, 0.1)
        self.target_speed = 20.0
    
    def compute_control(self, current_state: dict, target_path: list) -> np.ndarray:
        if not target_path:
            return np.array([0, 0])
        
        current_pos = np.array([current_state['x'], current_state['y']])
        target_point = self._find_target_point(current_pos, current_state['yaw'], target_path)
        
        steering = self._compute_steering(current_state, target_point)
        acceleration = self._compute_acceleration(current_state)
        
        return np.array([steering, acceleration])
    
    def _find_target_point(self, current_pos: np.ndarray, current_yaw: float, 
                          path: list) -> np.ndarray:
        lookahead_distance = 30
        
        for point in path:
            point_pos = np.array(point)
            distance = np.linalg.norm(point_pos - current_pos)
            if distance >= lookahead_distance:
                return point_pos
        
        return np.array(path[-1]) if path else current_pos
    
    def _compute_steering(self, current_state: dict, target_point: np.ndarray) -> float:
        current_pos = np.array([current_state['x'], current_state['y']])
        current_yaw = current_state['yaw']
        
        target_vector = target_point - current_pos
        target_angle = np.arctan2(target_vector[1], target_vector[0])
        
        angle_error = target_angle - current_yaw
        angle_error = (angle_error + np.pi) % (2 * np.pi) - np.pi
        
        steering = self.steering_pid.compute(angle_error, 0)
        steering = np.clip(steering, -0.5, 0.5)
        
        return steering
    
    def _compute_acceleration(self, current_state: dict) -> float:
        speed_error = self.target_speed - current_state['speed']
        acceleration = self.speed_pid.compute(speed_error, 0)
        acceleration = np.clip(acceleration, -5, 5)
        
        return acceleration