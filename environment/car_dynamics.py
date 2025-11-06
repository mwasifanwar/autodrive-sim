import numpy as np

class VehicleDynamics:
    def __init__(self):
        self.mass = 1500
        self.wheelbase = 2.5
        self.max_steering = 0.5
        self.max_acceleration = 5
        self.max_braking = -8
        
    def bicycle_model(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        x, y, yaw, v = state
        steering, acceleration = control
        
        steering = np.clip(steering, -self.max_steering, self.max_steering)
        acceleration = np.clip(acceleration, self.max_braking, self.max_acceleration)
        
        beta = np.arctan(0.5 * np.tan(steering))
        
        new_v = v + acceleration * dt
        new_v = np.clip(new_v, 0, 30)
        
        new_x = x + new_v * np.cos(yaw + beta) * dt
        new_y = y + new_v * np.sin(yaw + beta) * dt
        new_yaw = yaw + (new_v * np.tan(steering) / self.wheelbase) * dt
        
        return np.array([new_x, new_y, new_yaw, new_v])