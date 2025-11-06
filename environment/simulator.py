import pygame
import numpy as np
import math
from typing import Tuple, Dict, Any

class DrivingSimulator:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.screen_width = config.get('screen_width', 800)
        self.screen_height = config.get('screen_height', 600)
        self.track_width = config.get('track_width', 200)
        self.dt = config.get('time_step', 0.1)
        
        self.road_points = self._generate_track()
        self.ego_vehicle = None
        self.npc_vehicles = []
        self.obstacles = []
        
        pygame.init()
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption("AutoDrive Sim - mwasifanwar")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
    
    def _generate_track(self) -> np.ndarray:
        t = np.linspace(0, 2 * np.pi, 100)
        x = 400 + 300 * np.cos(t)
        y = 300 + 200 * np.sin(t)
        return np.column_stack((x, y))
    
    def reset(self) -> np.ndarray:
        self.ego_vehicle = {
            'x': 400, 'y': 300, 'yaw': 0, 'speed': 0,
            'steering': 0, 'acceleration': 0
        }
        self._spawn_npc_vehicles()
        return self._get_observation()
    
    def _spawn_npc_vehicles(self):
        self.npc_vehicles = []
        for i in range(3):
            angle = 2 * np.pi * i / 3
            self.npc_vehicles.append({
                'x': 400 + 250 * np.cos(angle),
                'y': 300 + 150 * np.sin(angle),
                'yaw': angle,
                'speed': 5 + i * 2
            })
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        steering, acceleration = action
        self.ego_vehicle['steering'] = np.clip(steering, -0.5, 0.5)
        self.ego_vehicle['acceleration'] = np.clip(acceleration, -5, 5)
        
        self._update_ego_vehicle()
        self._update_npc_vehicles()
        
        observation = self._get_observation()
        reward = self._calculate_reward()
        done = self._check_termination()
        info = self._get_info()
        
        return observation, reward, done, info
    
    def _update_ego_vehicle(self):
        dt = self.dt
        vehicle = self.ego_vehicle
        
        vehicle['speed'] += vehicle['acceleration'] * dt
        vehicle['speed'] = np.clip(vehicle['speed'], 0, 30)
        
        max_steering = 0.5
        steering = np.clip(vehicle['steering'], -max_steering, max_steering)
        
        wheelbase = 2.5
        if abs(vehicle['speed']) > 0.1:
            beta = np.arctan(0.5 * np.tan(steering))
            vehicle['x'] += vehicle['speed'] * np.cos(vehicle['yaw'] + beta) * dt
            vehicle['y'] += vehicle['speed'] * np.sin(vehicle['yaw'] + beta) * dt
            vehicle['yaw'] += (vehicle['speed'] * np.tan(steering) / wheelbase) * dt
        
        vehicle['yaw'] = vehicle['yaw'] % (2 * np.pi)
    
    def _update_npc_vehicles(self):
        for npc in self.npc_vehicles:
            npc['x'] += npc['speed'] * np.cos(npc['yaw']) * self.dt
            npc['y'] += npc['speed'] * np.sin(npc['yaw']) * self.dt
            
            closest_point = self._find_closest_road_point(npc['x'], npc['y'])
            target_yaw = np.arctan2(closest_point[1] - npc['y'], closest_point[0] - npc['x'])
            npc['yaw'] = 0.1 * target_yaw + 0.9 * npc['yaw']
    
    def _find_closest_road_point(self, x: float, y: float) -> Tuple[float, float]:
        distances = np.sqrt((self.road_points[:, 0] - x)**2 + (self.road_points[:, 1] - y)**2)
        closest_idx = np.argmin(distances)
        next_idx = (closest_idx + 5) % len(self.road_points)
        return self.road_points[next_idx]
    
    def _get_observation(self) -> np.ndarray:
        vehicle = self.ego_vehicle
        
        lidar_points = 16
        lidar_data = np.zeros(lidar_points)
        for i in range(lidar_points):
            angle = vehicle['yaw'] + 2 * np.pi * i / lidar_points
            lidar_data[i] = self._cast_lidar_ray(vehicle['x'], vehicle['y'], angle)
        
        speed_data = np.array([vehicle['speed'] / 30.0])
        steering_data = np.array([vehicle['steering']])
        
        return np.concatenate([lidar_data, speed_data, steering_data])
    
    def _cast_lidar_ray(self, x: float, y: float, angle: float) -> float:
        max_distance = 200
        step = 2
        
        for distance in range(0, max_distance, step):
            check_x = x + distance * np.cos(angle)
            check_y = y + distance * np.sin(angle)
            
            if self._check_collision(check_x, check_y):
                return distance / max_distance
        
        return 1.0
    
    def _check_collision(self, x: float, y: float) -> bool:
        road_distances = np.sqrt((self.road_points[:, 0] - x)**2 + (self.road_points[:, 1] - y)**2)
        min_road_dist = np.min(road_distances)
        
        if min_road_dist > self.track_width / 2:
            return True
        
        for npc in self.npc_vehicles:
            dist = np.sqrt((npc['x'] - x)**2 + (npc['y'] - y)**2)
            if dist < 20:
                return True
        
        return False
    
    def _calculate_reward(self) -> float:
        vehicle = self.ego_vehicle
        
        road_distances = np.sqrt((self.road_points[:, 0] - vehicle['x'])**2 + 
                               (self.road_points[:, 1] - vehicle['y'])**2)
        min_road_dist = np.min(road_distances)
        
        center_reward = 1.0 - (min_road_dist / (self.track_width / 2))
        speed_reward = vehicle['speed'] / 30.0
        
        collision_penalty = 0.0
        if self._check_collision(vehicle['x'], vehicle['y']):
            collision_penalty = -10.0
        
        smooth_penalty = -0.1 * abs(vehicle['steering'])
        
        return center_reward + speed_reward + collision_penalty + smooth_penalty
    
    def _check_termination(self) -> bool:
        vehicle = self.ego_vehicle
        
        if self._check_collision(vehicle['x'], vehicle['y']):
            return True
        
        road_distances = np.sqrt((self.road_points[:, 0] - vehicle['x'])**2 + 
                               (self.road_points[:, 1] - vehicle['y'])**2)
        min_road_dist = np.min(road_distances)
        
        if min_road_dist > self.track_width / 2:
            return True
        
        return False
    
    def _get_info(self) -> Dict[str, Any]:
        return {
            'speed': self.ego_vehicle['speed'],
            'position': (self.ego_vehicle['x'], self.ego_vehicle['y']),
            'collision': self._check_collision(self.ego_vehicle['x'], self.ego_vehicle['y'])
        }
    
    def render(self):
        self.screen.fill((0, 0, 0))
        
        pygame.draw.lines(self.screen, (255, 255, 255), True, self.road_points, 5)
        
        ego_color = (0, 255, 0)
        self._draw_vehicle(self.ego_vehicle, ego_color)
        
        for npc in self.npc_vehicles:
            self._draw_vehicle(npc, (255, 0, 0))
        
        lidar_points = 16
        for i in range(lidar_points):
            angle = self.ego_vehicle['yaw'] + 2 * np.pi * i / lidar_points
            distance = self._cast_lidar_ray(self.ego_vehicle['x'], self.ego_vehicle['y'], angle) * 200
            end_x = self.ego_vehicle['x'] + distance * np.cos(angle)
            end_y = self.ego_vehicle['y'] + distance * np.sin(angle)
            pygame.draw.line(self.screen, (0, 255, 255), 
                           (self.ego_vehicle['x'], self.ego_vehicle['y']),
                           (end_x, end_y), 1)
        
        speed_text = self.font.render(f"Speed: {self.ego_vehicle['speed']:.1f} m/s", True, (255, 255, 255))
        self.screen.blit(speed_text, (10, 10))
        
        pygame.display.flip()
        self.clock.tick(60)
    
    def _draw_vehicle(self, vehicle: Dict, color: Tuple[int, int, int]):
        x, y, yaw = vehicle['x'], vehicle['y'], vehicle['yaw']
        
        car_length = 20
        car_width = 10
        
        corners = []
        for dx, dy in [(-car_length/2, -car_width/2), (car_length/2, -car_width/2),
                       (car_length/2, car_width/2), (-car_length/2, car_width/2)]:
            rotated_x = x + dx * np.cos(yaw) - dy * np.sin(yaw)
            rotated_y = y + dx * np.sin(yaw) + dy * np.cos(yaw)
            corners.append((rotated_x, rotated_y))
        
        pygame.draw.polygon(self.screen, color, corners)
        
        front_x = x + car_length/2 * np.cos(yaw)
        front_y = y + car_length/2 * np.sin(yaw)
        pygame.draw.circle(self.screen, (255, 255, 0), (int(front_x), int(front_y)), 3)
    
    def close(self):
        pygame.quit()