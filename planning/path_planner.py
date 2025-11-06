import numpy as np
from typing import List, Tuple

class PathPlanner:
    def __init__(self):
        self.waypoints = []
    
    def generate_path(self, start: Tuple[float, float], 
                     goal: Tuple[float, float], 
                     obstacles: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        path = [start]
        
        current_pos = np.array(start)
        goal_pos = np.array(goal)
        
        max_iterations = 100
        step_size = 10
        
        for _ in range(max_iterations):
            direction = goal_pos - current_pos
            distance = np.linalg.norm(direction)
            
            if distance < step_size:
                path.append(goal)
                break
            
            direction = direction / distance
            new_pos = current_pos + direction * step_size
            
            if not self._check_collision(new_pos, obstacles):
                path.append(tuple(new_pos))
                current_pos = new_pos
            else:
                perpendicular = np.array([-direction[1], direction[0]])
                new_pos = current_pos + perpendicular * step_size
                if not self._check_collision(new_pos, obstacles):
                    path.append(tuple(new_pos))
                    current_pos = new_pos
        
        return path
    
    def _check_collision(self, point: np.ndarray, obstacles: List[Tuple[float, float]], 
                        safe_distance: float = 20) -> bool:
        for obstacle in obstacles:
            dist = np.linalg.norm(point - np.array(obstacle))
            if dist < safe_distance:
                return True
        return False