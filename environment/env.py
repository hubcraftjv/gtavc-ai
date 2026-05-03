"""
environment/env.py
Gymnasium-compatible environment wrapping GTA Vice City.

The agent observes: [x, y, z, health, speed, heading, wanted_level,
                     dist_to_goal, angle_to_goal]
The agent chooses:  one of 7 discrete actions (see config.yaml)
The reward is:      shaped by distance progress, health loss, wanted level

Usage:
    env = GTAViceCityEnv(goal=(100.0, -200.0))
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""

import math
import time
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from rich.console import Console

from controller.input import GameController
from memory.reader import MemoryReader, GameState

console = Console()

# Observation vector indices (keep in sync with config.yaml observation.fields)
OBS_X            = 0
OBS_Y            = 1
OBS_Z            = 2
OBS_HEALTH       = 3
OBS_SPEED        = 4
OBS_HEADING      = 5
OBS_WANTED       = 6
OBS_DIST_GOAL    = 7
OBS_ANGLE_GOAL   = 8
OBS_SIZE         = 9


class GTAViceCityEnv(gym.Env):
    """
    Gymnasium environment for GTA Vice City.

    Parameters
    ----------
    goal : (float, float)
        Target (X, Y) world coordinates the agent should drive toward.
    config_path : str
        Path to config.yaml.
    max_steps : int
        Episode terminates after this many steps (truncation).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        goal: Tuple[float, float] = (0.0, 0.0),
        config_path: str = "config.yaml",
        max_steps: int = 2000,
    ):
        super().__init__()

        with open(config_path, "r") as f:
            self._cfg = yaml.safe_load(f)

        self._goal_x, self._goal_y = goal
        self._max_steps = max_steps
        self._step_delay: float = self._cfg["game"]["step_delay"]
        self._rew_cfg: dict = self._cfg["reward"]

        # Gymnasium spaces
        self.action_space = gym.spaces.Discrete(len(self._cfg["actions"]))

        # Observation: all floats, loosely bounded
        low  = np.array([-5000, -5000, -100,    0,    0, -math.pi, 0,    0, -math.pi], dtype=np.float32)
        high = np.array([ 5000,  5000,  500,  100, 200,  math.pi, 6, 9999,  math.pi], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        # Sub-components
        self._reader = MemoryReader(config_path)
        self._ctrl   = GameController(config_path)

        # Episode state
        self._step_count   = 0
        self._prev_dist    = None
        self._prev_health  = 100.0
        self._prev_x       = None
        self._prev_y       = None
        self._episode_reward = 0.0
        self._stuck_positions = []  # Track last N stuck positions
        self._max_stuck_memory = 5  # Remember last 5 stuck positions

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if not self._reader.is_attached:
            ok = self._reader.attach()
            if not ok:
                raise RuntimeError(
                    "Could not attach to GTA Vice City. "
                    "Make sure the game is running before calling reset()."
                )

        self._ctrl.release_all()
        self._step_count     = 0
        self._episode_reward = 0.0
        self._stuck_positions = []  # Clear stuck positions on episode reset

        # Wait a moment for the game to stabilise after a reload
        time.sleep(0.5)

        state = self._reader.read_state()
        self._prev_dist   = self._dist_to_goal(state.player_x, state.player_y)
        self._prev_health = state.health
        self._prev_x      = state.player_x
        self._prev_y      = state.player_y

        obs  = self._build_obs(state)
        info = self._build_info(state)
        return obs, info

    def step(self, action: int):
        # 1. Send the action to the game
        self._ctrl.execute(int(action))

        # 2. Wait for the game to process it
        time.sleep(self._step_delay)

        # 3. Read the new game state
        state = self._reader.read_state()

        # 4. Compute reward
        reward = self._compute_reward(state)
        self._episode_reward += reward

        # 5. Check termination
        terminated = state.is_dead
        truncated  = self._step_count >= self._max_steps

        goal_reached = (
            self._dist_to_goal(state.player_x, state.player_y)
            < self._rew_cfg["goal_radius"]
        )
        if goal_reached:
            reward    += self._rew_cfg["goal_reached_bonus"]
            terminated = True

        # 6. Update trackers
        self._prev_dist   = self._dist_to_goal(state.player_x, state.player_y)
        self._prev_health = state.health
        self._prev_x      = state.player_x
        self._prev_y      = state.player_y
        self._step_count += 1

        obs  = self._build_obs(state)
        info = self._build_info(state, goal_reached=goal_reached)
        return obs, reward, terminated, truncated, info

    def close(self):
        self._ctrl.release_all()
        self._reader.detach()

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def _compute_reward(self, state: GameState) -> float:
        r = self._cfg["reward"]
        reward = 0.0

        # Progress reward: positive if agent got closer to goal
        curr_dist  = self._dist_to_goal(state.player_x, state.player_y)
        dist_delta = (self._prev_dist or curr_dist) - curr_dist
        reward += dist_delta * r["distance_reduction_scale"]

        # Health loss penalty
        health_lost = max(0.0, self._prev_health - state.health)
        reward -= health_lost * r["health_loss_penalty"]

        # Wanted level penalty (per step)
        reward -= state.wanted_level * r["wanted_level_penalty"]

        # Stuck penalty (hitting walls, barricades, getting wedged)
        if self._prev_x is not None and self._prev_y is not None:
            movement = math.sqrt(
                (state.player_x - self._prev_x) ** 2 +
                (state.player_y - self._prev_y) ** 2
            )
            
            is_stuck = movement < r["stuck_threshold"]
            
            if is_stuck:
                # Apply base stuck penalty
                reward += r["stuck_penalty"]
                
                # Record this stuck position
                stuck_pos = (state.player_x, state.player_y)
                self._stuck_positions.append(stuck_pos)
                
                # Keep only last N stuck positions
                if len(self._stuck_positions) > self._max_stuck_memory:
                    self._stuck_positions.pop(0)
                
                # Extra penalty if stuck near previous stuck positions (stuck loop)
                for prev_stuck_x, prev_stuck_y in self._stuck_positions[:-1]:
                    dist_to_prev_stuck = math.sqrt(
                        (state.player_x - prev_stuck_x) ** 2 +
                        (state.player_y - prev_stuck_y) ** 2
                    )
                    if dist_to_prev_stuck < r.get("stuck_loop_radius", 10.0):
                        reward += r.get("stuck_loop_penalty", -1.0)
                        break
            else:
                # Not stuck - reward for moving away from stuck positions
                if len(self._stuck_positions) > 0:
                    # Calculate average distance to recent stuck positions
                    avg_dist_to_stuck = sum(
                        math.sqrt(
                            (state.player_x - sx) ** 2 +
                            (state.player_y - sy) ** 2
                        )
                        for sx, sy in self._stuck_positions
                    ) / len(self._stuck_positions)
                    
                    # Bonus for being far from stuck positions
                    if avg_dist_to_stuck > 20.0:
                        reward += r.get("escape_stuck_bonus", 0.5)

        # Proximity bonus - exponentially increases as agent approaches goal
        # This encourages "closing the deal" instead of driving away when close
        proximity_bonus_scale = r.get("proximity_bonus_scale", 0.1)
        if curr_dist < 100.0:  # Only apply when reasonably close
            # Inverse distance reward: closer = higher reward
            proximity_reward = proximity_bonus_scale * (100.0 - curr_dist) / 10.0
            reward += proximity_reward

        # Death penalty
        if state.is_dead:
            reward += r["death_penalty"]

        # Time penalty (discourages idling)
        reward += r["time_penalty"]

        return float(reward)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _dist_to_goal(self, x: float, y: float) -> float:
        return math.sqrt((x - self._goal_x) ** 2 + (y - self._goal_y) ** 2)

    def _angle_to_goal(self, x: float, y: float, heading: float) -> float:
        """Angle from current heading to goal direction, in [-pi, pi]."""
        dx = self._goal_x - x
        dy = self._goal_y - y
        goal_angle = math.atan2(dy, dx)
        diff = goal_angle - heading
        # Normalise to [-pi, pi]
        while diff >  math.pi: diff -= 2 * math.pi
        while diff < -math.pi: diff += 2 * math.pi
        return diff

    def _build_obs(self, state: GameState) -> np.ndarray:
        dist  = self._dist_to_goal(state.player_x, state.player_y)
        angle = self._angle_to_goal(state.player_x, state.player_y, state.heading)
        obs = np.array([
            state.player_x,
            state.player_y,
            state.player_z,
            state.health,
            state.speed,
            state.heading,
            float(state.wanted_level),
            dist,
            angle,
        ], dtype=np.float32)
        return obs

    def _build_info(self, state: GameState, goal_reached: bool = False) -> dict:
        return {
            "step":           self._step_count,
            "episode_reward": self._episode_reward,
            "episode_length": self._step_count,
            "health":         state.health,
            "wanted_level":   state.wanted_level,
            "dist_to_goal":   self._dist_to_goal(state.player_x, state.player_y),
            "goal_reached":   goal_reached,
            "is_dead":        state.is_dead,
        }
