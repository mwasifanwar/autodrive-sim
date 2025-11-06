import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
from environment.simulator import DrivingSimulator
from rl.td3 import TD3
from utils.config import Config
from utils.visualization import Visualizer
from utils.logger import Logger

def main():
    config = Config()
    
    env = DrivingSimulator(config.get('environment', {}))
    state_dim = 18
    action_dim = 2
    
    agent = TD3(state_dim, action_dim, config.get('td3', {}))
    visualizer = Visualizer()
    logger = Logger()
    
    num_episodes = config.get('training.episodes', 1000)
    max_steps = 1000
    
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        for step in range(max_steps):
            action = agent.select_action(state)
            
            next_state, reward, done, info = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train()
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if episode % 50 == 0:
                env.render()
            
            if done:
                break
        
        visualizer.update_metrics(total_reward, steps)
        logger.log_episode(episode, total_reward, steps)
        
        if episode % 10 == 0:
            visualizer.plot_training_progress()
            print(f"Episode {episode}, Total Reward: {total_reward:.2f}, Steps: {steps}")
    
    torch.save({
        'actor_state_dict': agent.actor.state_dict(),
        'critic_state_dict': agent.critic.state_dict(),
    }, 'models/td3_agent.pth')
    
    env.close()

if __name__ == "__main__":
    main()