import matplotlib.pyplot as plt
import numpy as np

class Visualizer:
    def __init__(self):
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.episode_rewards = []
        self.episode_lengths = []
    
    def update_metrics(self, episode_reward: float, episode_length: int):
        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_length)
    
    def plot_training_progress(self):
        self.axes[0, 0].clear()
        self.axes[0, 0].plot(self.episode_rewards)
        self.axes[0, 0].set_title('Episode Rewards')
        self.axes[0, 0].set_xlabel('Episode')
        self.axes[0, 0].set_ylabel('Total Reward')
        
        self.axes[0, 1].clear()
        self.axes[0, 1].plot(self.episode_lengths)
        self.axes[0, 1].set_title('Episode Lengths')
        self.axes[0, 1].set_xlabel('Episode')
        self.axes[0, 1].set_ylabel('Steps')
        
        self.axes[1, 0].clear()
        if len(self.episode_rewards) > 10:
            moving_avg = np.convolve(self.episode_rewards, np.ones(10)/10, mode='valid')
            self.axes[1, 0].plot(moving_avg)
            self.axes[1, 0].set_title('Moving Average Reward (window=10)')
            self.axes[1, 0].set_xlabel('Episode')
            self.axes[1, 0].set_ylabel('Average Reward')
        
        self.axes[1, 1].clear()
        success_rate = np.mean(np.array(self.episode_lengths) > 100)
        self.axes[1, 1].bar(['Success Rate'], [success_rate])
        self.axes[1, 1].set_title('Success Rate')
        self.axes[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.pause(0.01)