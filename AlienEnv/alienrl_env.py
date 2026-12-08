"""Gymnasium environment for Assetto Corsa (AlienRL)."""

import json
import socket
import time
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from AlienEnv.controller import GameController
from AlienEnv.gamestate import GameState
from AlienEnv.reward import RewardConfig, compute_reward
from AlienEnv.utils import ActionSmoother, TrackGeometry


class AlienRLEnv(gym.Env):
    """Custom Gymnasium environment wrapping Assetto Corsa telemetry and controls."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(
        self,
        use_vision: bool = False,
        action_smoothing_alpha: float = 0.8,
        stuck_timeout_s: float = 15.0,
        episode_step_count: int = 2048,
        enable_udp_telemetry: bool = False,
        udp_host: str = "localhost",
        udp_port: int = 12345,
        reward_config: RewardConfig | None = None,
        controller=None,
        game_state=None,
    ) -> None:
        super().__init__()

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.observation_space = spaces.Dict(
            {
                "framestack": spaces.Box(
                    low=0.0, high=1.0, shape=(4, 3, 84, 84), dtype=np.float32
                ),
                "telemetry": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32
                ),
            }
        )

        self.use_vision = use_vision
        self.stuck_timeout_s = float(stuck_timeout_s)
        self.episode_step_count = int(episode_step_count)
        self.enable_udp_telemetry = bool(enable_udp_telemetry)
        self.udp_host = udp_host
        self.udp_port = udp_port
        self.reward_config = (
            reward_config if reward_config is not None else RewardConfig()
        )

        self.controller = controller if controller is not None else GameController()
        self.game_state = (
            game_state if game_state is not None else GameState(use_vision=use_vision)
        )
        self.smoother = ActionSmoother(alpha=action_smoothing_alpha)

        self._udp_socket: socket.socket | None = (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if self.enable_udp_telemetry
            else None
        )
        self._track_geometry: TrackGeometry | None = getattr(
            self.game_state, "track_geometry", None
        )

        self.prev_coords: np.ndarray | None = None
        self.coords_updated_time: float = time.time()
        self.prev_norm_car_position: float | None = None
        self.is_hard_reset: bool = False
        self.step_count: int = 0

    def _get_track_geometry(self) -> TrackGeometry:
        if self._track_geometry is None:
            self._track_geometry = TrackGeometry()
        return self._track_geometry

    def _send_udp_telemetry(self, message: dict[str, float]) -> None:
        if self._udp_socket is None:
            return
        try:
            payload = json.dumps(message).encode("utf-8")
            self._udp_socket.sendto(payload, (self.udp_host, self.udp_port))
        except OSError:
            pass

    def step(self, action):
        clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        smoothed = self.smoother.smooth(clipped_action)
        self.controller.set_inputs(float(smoothed[0]), float(smoothed[1]))

        framestack, telemetry, raw_telemetry = self.game_state.get_obs()
        observation = {"framestack": framestack, "telemetry": telemetry}

        if "theta_deg" in raw_telemetry and "dist_to_centreline" in raw_telemetry:
            theta_deg = float(raw_telemetry["theta_deg"])
            dist_to_centreline = float(raw_telemetry["dist_to_centreline"])
        else:
            car_coords = (float(raw_telemetry["x"]), float(raw_telemetry["y"]))
            car_heading = float(raw_telemetry["heading"])
            theta_deg, dist_to_centreline = (
                self._get_track_geometry().orientation_and_distance(
                    car_coords, car_heading
                )
            )

        reward, crashed, breakdown = compute_reward(
            raw_telemetry,
            self.prev_norm_car_position,
            theta_deg,
            dist_to_centreline,
            self.reward_config,
        )

        stuck = False
        current_coords = np.round(
            np.array(
                [
                    raw_telemetry["x"],
                    raw_telemetry["y"],
                    raw_telemetry.get("z", 0.0),
                ],
                dtype=np.float64,
            ),
            0,
        )
        now = time.time()
        if self.prev_coords is not None and np.array_equal(
            self.prev_coords, current_coords
        ):
            if (now - self.coords_updated_time) > self.stuck_timeout_s:
                stuck = True
                self.coords_updated_time = now
        else:
            self.prev_coords = current_coords
            self.coords_updated_time = now

        if stuck:
            reward = self.reward_config.stuck_penalty
            breakdown["total"] = float(reward)

        terminated = bool(crashed or stuck)
        if terminated:
            self.is_hard_reset = True

        self.step_count += 1
        truncated = bool(
            (self.step_count >= self.episode_step_count) and not terminated
        )

        self.prev_norm_car_position = float(raw_telemetry["normalizedCarPosition"])
        self._send_udp_telemetry(breakdown)

        info = dict(raw_telemetry)
        info["reward_breakdown"] = breakdown
        info["crashed"] = crashed
        info["stuck"] = stuck

        return observation, float(reward), terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.is_hard_reset:
            self.controller.reset_inputs()
            self.controller.restart_session()

        framestack, telemetry, raw_telemetry = self.game_state.get_obs()

        self.step_count = 0
        self.is_hard_reset = False
        self.prev_coords = None
        self.coords_updated_time = time.time()
        self.smoother.reset()
        self.prev_norm_car_position = float(raw_telemetry["normalizedCarPosition"])

        return {"framestack": framestack, "telemetry": telemetry}, raw_telemetry

    def close(self) -> None:
        if self._udp_socket is not None:
            self._udp_socket.close()
            self._udp_socket = None
        self.controller.close()
        self.game_state.close()
