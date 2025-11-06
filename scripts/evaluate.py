import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
from environment.simulator import DrivingSimulator
from rl.dqn import DQN
from utils.config import Config

def main():
    config = Config()
    
    env = DrivingSimulator(config.get('environment', {}))
    state_dim = 18
    action_dim = 9
    
    model = DQN(state_dim, action_dim)
    model.load_state_dict(torch.load('models/dqn_agent.pth'))
    model.eval()
    
    num_episodes = 10
    
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        
        while True:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = model(state_tensor)
                action = q_values.argmax().item()
            
            steering = (action % 3 - 1) * 0.3
            acceleration = (action // 3 - 1) * 2
            
            next_state, reward, done, info = env.step(np.array([steering, acceleration]))
            
            env.render()
            
            state = next_state
            total_reward += reward
            
            if done:
                print(f"Evaluation Episode {episode}, Total Reward: {total_reward:.2f}")
                break
    
    env.close()

if __name__ == "__main__":
    main()