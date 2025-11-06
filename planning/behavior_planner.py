import numpy as np
from enum import Enum

class BehaviorState(Enum):
    LANE_FOLLOW = 0
    LANE_CHANGE_LEFT = 1
    LANE_CHANGE_RIGHT = 2
    STOP = 3
    YIELD = 4

class BehaviorPlanner:
    def __init__(self):
        self.current_state = BehaviorState.LANE_FOLLOW
        self.state_transitions = {
            BehaviorState.LANE_FOLLOW: [BehaviorState.LANE_CHANGE_LEFT, BehaviorState.LANE_CHANGE_RIGHT, BehaviorState.STOP],
            BehaviorState.LANE_CHANGE_LEFT: [BehaviorState.LANE_FOLLOW],
            BehaviorState.LANE_CHANGE_RIGHT: [BehaviorState.LANE_FOLLOW],
            BehaviorState.STOP: [BehaviorState.LANE_FOLLOW]
        }
    
    def plan_behavior(self, ego_state: dict, surrounding_vehicles: list, 
                     traffic_lights: list, road_geometry: dict) -> BehaviorState:
        front_vehicle = self._get_front_vehicle(ego_state, surrounding_vehicles)
        
        if self._should_stop(ego_state, traffic_lights):
            return BehaviorState.STOP
        elif self._should_change_lane(ego_state, front_vehicle):
            if self._can_change_left(ego_state, surrounding_vehicles):
                return BehaviorState.LANE_CHANGE_LEFT
            elif self._can_change_right(ego_state, surrounding_vehicles):
                return BehaviorState.LANE_CHANGE_RIGHT
        
        return BehaviorState.LANE_FOLLOW
    
    def _get_front_vehicle(self, ego_state: dict, surrounding_vehicles: list):
        ego_x, ego_y = ego_state['x'], ego_state['y']
        ego_yaw = ego_state['yaw']
        
        front_vehicles = []
        for vehicle in surrounding_vehicles:
            rel_x = vehicle['x'] - ego_x
            rel_y = vehicle['y'] - ego_y
            
            forward_distance = rel_x * np.cos(ego_yaw) + rel_y * np.sin(ego_yaw)
            lateral_distance = -rel_x * np.sin(ego_yaw) + rel_y * np.cos(ego_yaw)
            
            if forward_distance > 0 and abs(lateral_distance) < 20:
                front_vehicles.append((forward_distance, vehicle))
        
        if front_vehicles:
            return min(front_vehicles, key=lambda x: x[0])[1]
        return None
    
    def _should_stop(self, ego_state: dict, traffic_lights: list) -> bool:
        return False
    
    def _should_change_lane(self, ego_state: dict, front_vehicle) -> bool:
        if front_vehicle and front_vehicle['speed'] < ego_state['speed'] - 2:
            return True
        return False
    
    def _can_change_left(self, ego_state: dict, surrounding_vehicles: list) -> bool:
        return True
    
    def _can_change_right(self, ego_state: dict, surrounding_vehicles: list) -> bool:
        return True
