import numpy as np
from scipy.optimize import minimize

class MPCController:
    def __init__(self, horizon: int = 10):
        self.horizon = horizon
        self.dt = 0.1
        self.weights = {
            'tracking': 1.0,
            'steering': 0.1,
            'acceleration': 0.1,
            'terminal': 10.0
        }
    
    def solve(self, current_state: np.ndarray, reference_path: np.ndarray) -> np.ndarray:
        x0 = np.zeros(2 * self.horizon)
        bounds = [(-0.5, 0.5) if i % 2 == 0 else (-5, 5) for i in range(2 * self.horizon)]
        
        result = minimize(self._cost_function, x0, 
                         args=(current_state, reference_path),
                         bounds=bounds, method='SLSQP')
        
        return result.x[:2]
    
    def _cost_function(self, controls: np.ndarray, current_state: np.ndarray, 
                      reference_path: np.ndarray) -> float:
        cost = 0.0
        state = current_state.copy()
        
        for i in range(self.horizon):
            steering = controls[2*i]
            acceleration = controls[2*i+1]
            
            state = self._vehicle_model(state, steering, acceleration)
            
            ref_point = reference_path[min(i, len(reference_path)-1)]
            tracking_error = np.linalg.norm(state[:2] - ref_point[:2])
            
            cost += self.weights['tracking'] * tracking_error
            cost += self.weights['steering'] * steering**2
            cost += self.weights['acceleration'] * acceleration**2
        
        terminal_error = np.linalg.norm(state[:2] - reference_path[-1][:2])
        cost += self.weights['terminal'] * terminal_error
        
        return cost
    
    def _vehicle_model(self, state: np.ndarray, steering: float, acceleration: float) -> np.ndarray:
        x, y, yaw, v = state
        
        v_new = v + acceleration * self.dt
        v_new = np.clip(v_new, 0, 30)
        
        wheelbase = 2.5
        beta = np.arctan(0.5 * np.tan(steering))
        
        x_new = x + v_new * np.cos(yaw + beta) * self.dt
        y_new = y + v_new * np.sin(yaw + beta) * self.dt
        yaw_new = yaw + (v_new * np.tan(steering) / wheelbase) * self.dt
        
        return np.array([x_new, y_new, yaw_new, v_new])
