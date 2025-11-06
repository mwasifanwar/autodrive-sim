import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
from environment.simulator import DrivingSimulator
from rl.dqn import DQNAgent
from utils.config import Config
from utils.visualization import Visualizer

def main():
    config = Config()
    
    env = DrivingSimulator(config.get('environment', {}))
    state_dim = 18
    action_dim = 9
    
    agent = DQNAgent(state_dim, action_dim, config.get('rl', {}))
    visualizer = Visualizer()
    
    num_episodes = config.get('training.episodes', 1000)
    
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        while True:
            action = agent.select_action(state)
            
            steering = (action % 3 - 1) * 0.3
            acceleration = (action // 3 - 1) * 2
            
            next_state, reward, done, info = env.step(np.array([steering, acceleration]))
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train_step()
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if episode % 10 == 0:
                env.render()
            
            if done:
                break
        
        visualizer.update_metrics(total_reward, steps)
        
        if episode % 10 == 0:
            visualizer.plot_training_progress()
            print(f"Episode {episode}, Total Reward: {total_reward:.2f}, Steps: {steps}")
    
    torch.save(agent.policy_net.state_dict(), 'models/dqn_agent.pth')
    env.close()

if __name__ == "__main__":
    main()