import json
import time
from datetime import datetime
from typing import Dict, Any

class Logger:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        self.start_time = time.time()
        self.episode_data = []
        
    def log_episode(self, episode: int, reward: float, steps: int, 
                   additional_info: Dict[str, Any] = None):
        episode_log = {
            'episode': episode,
            'reward': reward,
            'steps': steps,
            'timestamp': datetime.now().isoformat(),
            'additional_info': additional_info or {}
        }
        
        self.episode_data.append(episode_log)
        
        if episode % 10 == 0:
            self._save_logs()
    
    def _save_logs(self):
        filename = f"{self.log_dir}/training_log_{int(self.start_time)}.json"
        with open(filename, 'w') as f:
            json.dump(self.episode_data, f, indent=2)