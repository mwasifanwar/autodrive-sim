import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import time
from environment.simulator import DrivingSimulator
from control.controller import VehicleController
from control.mpc_controller import MPCController
from utils.config import Config

def benchmark_controller(controller_type: str, num_episodes: int = 100):
    config = Config()
    env = DrivingSimulator(config.get('environment', {}))
    
    if controller_type == "pid":
        controller = VehicleController()
    elif controller_type == "mpc":
        controller = MPCController()
    
    success_count = 0
    total_rewards = []
    episode_lengths = []
    computation_times = []
    
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        while True:
            start_time = time.time()
            
            current_state = {
                'x': state[0], 'y': state[1], 'yaw': state[2], 'speed': state[3]
            }
            
            if controller_type == "pid":
                control = controller.compute_control(current_state, [])
            else:
                control = controller.solve(np.array([state[0], state[1], state[2], state[3]]), 
                                         np.array([[400, 300]]))
            
            computation_time = time.time() - start_time
            computation_times.append(computation_time)
            
            state, reward, done, info = env.step(control)
            total_reward += reward
            steps += 1
            
            if done:
                if steps > 100:
                    success_count += 1
                break
        
        total_rewards.append(total_reward)
        episode_lengths.append(steps)
    
    env.close()
    
    print(f"\n{controller_type.upper()} Controller Benchmark Results:")
    print(f"Success Rate: {success_count/num_episodes*100:.1f}%")
    print(f"Average Reward: {np.mean(total_rewards):.2f}")
    print(f"Average Episode Length: {np.mean(episode_lengths):.1f} steps")
    print(f"Average Computation Time: {np.mean(computation_times)*1000:.2f} ms")
    
    return {
        'success_rate': success_count/num_episodes,
        'avg_reward': np.mean(total_rewards),
        'avg_length': np.mean(episode_lengths),
        'avg_computation_time': np.mean(computation_times)
    }

def main():
    print("AutoDrive Sim Benchmark Suite")
    print("=" * 50)
    
    pid_results = benchmark_controller("pid", 50)
    mpc_results = benchmark_controller("mpc", 50)
    
    print("\n" + "=" * 50)
    print("COMPARISON SUMMARY:")
    print(f"Success Rate: PID {pid_results['success_rate']*100:.1f}% vs MPC {mpc_results['success_rate']*100:.1f}%")
    print(f"Average Reward: PID {pid_results['avg_reward']:.2f} vs MPC {mpc_results['avg_reward']:.2f}")
    print(f"Computation Time: PID {pid_results['avg_computation_time']*1000:.2f} ms vs MPC {mpc_results['avg_computation_time']*1000:.2f} ms")

if __name__ == "__main__":
    main()