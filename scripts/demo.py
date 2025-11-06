import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from environment.simulator import DrivingSimulator
from control.controller import VehicleController
from planning.path_planner import PathPlanner
from utils.config import Config

def main():
    config = Config()
    env = DrivingSimulator(config.get('environment', {}))
    controller = VehicleController()
    planner = PathPlanner()
    
    state = env.reset()
    
    start_point = (state[0], state[1])
    goal_point = (500, 400)
    
    path = planner.generate_path(start_point, goal_point, [])
    
    while True:
        current_state = {
            'x': state[0], 'y': state[1], 'yaw': state[2], 'speed': state[3]
        }
        
        control = controller.compute_control(current_state, path)
        state, reward, done, info = env.step(control)
        
        env.render()
        
        if done:
            print("Simulation ended!")
            break
    
    env.close()

if __name__ == "__main__":
    main()
