import pygame
import numpy as np
from typing import List, Dict, Any

class TrafficSimulator:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.vehicles = []
        self.traffic_lights = []
        self.pedestrians = []
        self.obstacles = []
        
        self._initialize_traffic_network()
    
    def _initialize_traffic_network(self):
        intersections = [
            (200, 200), (600, 200), (200, 400), (600, 400)
        ]
        
        for i, (x, y) in enumerate(intersections):
            self.traffic_lights.append({
                'id': i,
                'position': (x, y),
                'state': 'green' if i % 2 == 0 else 'red',
                'timer': 0
            })
    
    def spawn_vehicle(self, vehicle_type: str, position: Tuple[float, float], 
                     route: List[Tuple[float, float]]):
        vehicle = {
            'type': vehicle_type,
            'position': position,
            'velocity': np.array([0.0, 0.0]),
            'route': route,
            'current_waypoint': 0,
            'behavior': 'normal'
        }
        self.vehicles.append(vehicle)
    
    def update(self, dt: float):
        self._update_traffic_lights(dt)
        self._update_vehicles(dt)
        self._update_pedestrians(dt)
    
    def _update_traffic_lights(self, dt: float):
        for light in self.traffic_lights:
            light['timer'] += dt
            if light['timer'] >= 30:  # Change every 30 seconds
                light['state'] = 'red' if light['state'] == 'green' else 'green'
                light['timer'] = 0
    
    def _update_vehicles(self, dt: float):
        for vehicle in self.vehicles:
            if vehicle['current_waypoint'] < len(vehicle['route']):
                target = vehicle['route'][vehicle['current_waypoint']]
                current_pos = np.array(vehicle['position'])
                
                direction = target - current_pos
                distance = np.linalg.norm(direction)
                
                if distance < 10:  # Reach waypoint
                    vehicle['current_waypoint'] += 1
                else:
                    direction = direction / distance
                    desired_velocity = direction * 8.0  # ~30 km/h
                    
                    # Simple vehicle dynamics
                    acceleration = (desired_velocity - vehicle['velocity']) * 2.0
                    vehicle['velocity'] += acceleration * dt
                    vehicle['position'] = tuple(current_pos + vehicle['velocity'] * dt)
    
    def _update_pedestrians(self, dt: float):
        pass