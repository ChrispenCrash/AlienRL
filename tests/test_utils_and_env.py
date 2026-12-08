"""Offline unit tests for track geometry, ActionSmoother, GameState, and AlienRLEnv."""

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from AlienEnv.alienrl_env import AlienRLEnv
from AlienEnv.gamestate import BonnetTransform, BumperTransform, GameState
from AlienEnv.utils import (
    ActionSmoother,
    TrackGeometry,
    get_difference_in_degrees,
    get_nearest_points,
    load_track_points,
)


class _DummyController:
    def __init__(self):
        self.events = []
        self.last_inputs = None

    def set_inputs(self, steer, gas_brake):
        self.last_inputs = (steer, gas_brake)
        self.events.append(("set_inputs", steer, gas_brake))

    def reset_inputs(self):
        self.events.append(("reset_inputs",))

    def restart_session(self):
        self.events.append(("restart_session",))

    def close(self):
        self.events.append(("close",))


class _DummyGameState:
    def __init__(self, controller_log=None):
        self.controller_log = controller_log
        self.track_geometry = TrackGeometry(load_track_points())
        self.obs_queue = []
        self.default_raw = {
            "x": -515.0,
            "y": -2352.5,
            "z": 0.0,
            "speed": 100.0,
            "heading": 0.0,
            "gear": 3,
            "steerAngle": 0.0,
            "brake": 0.0,
            "gas": 0.5,
            "normalizedCarPosition": 0.001,
            "num_wheels_off_track": 0,
            "car_damage": 0.0,
            "fl_ws": 0.1,
            "fr_ws": 0.1,
            "rl_ws": 0.1,
            "rr_ws": 0.1,
            "fl_sus": 0.08,
            "fr_sus": 0.08,
            "rl_sus": 0.09,
            "rr_sus": 0.09,
            "paused": False,
            "theta_deg": 0.0,
            "dist_to_centreline": 0.0,
        }

    def get_obs(self):
        if self.controller_log is not None:
            self.controller_log.append(("get_obs",))
        raw = dict(self.obs_queue.pop(0) if self.obs_queue else self.default_raw)
        framestack = np.zeros((4, 3, 84, 84), dtype=np.float32)
        telemetry = np.zeros((18,), dtype=np.float32)
        return framestack, telemetry, raw

    def close(self):
        pass


class _DummyTelemetry:
    def __init__(self, tyres_out=0, status=2, packet_id=1):
        self.graphics = SimpleNamespace(
            packetId=packet_id,
            status=status,
            carCoordinates=(-515.0, 0.0, 2352.5),
            normalizedCarPosition=0.001,
        )
        self.physics = SimpleNamespace(
            wheelSlip=(0.1, 0.2, 0.3, 0.4),
            suspensionTravel=(0.08, 0.08, 0.09, 0.09),
            carDamage=(0.0, 0.0, 0.0, 0.0, 0.0),
            speedKmh=120.0,
            heading=0.0,
            gear=3,
            steerAngle=0.0,
            brake=0.0,
            gas=0.8,
            numberOfTyresOut=tyres_out,
        )

    def close(self):
        pass


class _DummyFrameStack:
    def __init__(self, frame):
        self.frame = frame

    def get_latest_frame(self):
        return self.frame

    def get_framestack(self):
        return np.stack([self.frame] * 4, axis=0)

    def stop(self):
        pass


def test_track_geometry_wraparound_forward_direction():
    """Across N-1 -> 0 wraparound, get_nearest_points must not invert 180 degrees."""
    track_points = load_track_points()
    last_pt = track_points[-1]
    first_pt = track_points[0]
    midpoint = ((last_pt[1] + first_pt[1]) / 2.0, (last_pt[2] + first_pt[2]) / 2.0)

    p1, p2 = get_nearest_points(track_points, midpoint)
    seg_dx = p2[0] - p1[0]
    seg_dy = p2[1] - p1[1]
    expected_dx = first_pt[1] - last_pt[1]
    expected_dy = first_pt[2] - last_pt[2]

    # Dot product must be positive (same forward direction around the circuit)
    assert (seg_dx * expected_dx + seg_dy * expected_dy) > 0.0
    assert abs(get_difference_in_degrees(math.atan2(expected_dy, expected_dx), p1, p2)) < 25.0


def test_action_smoother_clip_and_reset():
    smoother = ActionSmoother(alpha=0.8, clip_range=(-1.0, 1.0))
    first = smoother.smooth(np.array([2.0, -3.0], dtype=np.float32))
    assert np.allclose(first, np.array([1.0, -1.0], dtype=np.float32))

    second = smoother.smooth(np.array([0.0, 0.0], dtype=np.float32))
    assert np.allclose(second, np.array([0.8, -0.8], dtype=np.float32))

    smoother.reset()
    after_reset = smoother.smooth(np.array([0.0, 0.5], dtype=np.float32))
    assert np.allclose(after_reset, np.array([0.0, 0.5], dtype=np.float32))


def test_env_observation_space_reset_ordering_and_truncation():
    """Verify (18,) telemetry space, restart before get_obs, no post-crash spike, and truncation."""
    ctrl = _DummyController()
    gs = _DummyGameState(controller_log=ctrl.events)
    env = AlienRLEnv(
        use_vision=False,
        episode_step_count=3,
        stuck_timeout_s=0.05,
        controller=ctrl,
        game_state=gs,
    )
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    assert obs["telemetry"].shape == (18,)

    # Step 1: advance to 0.80 of lap, then crash
    crash_raw = dict(gs.default_raw, normalizedCarPosition=0.80, car_damage=10.0)
    gs.obs_queue.append(crash_raw)
    _, crash_r, terminated, truncated, _ = env.step(np.array([0.0, 1.0], dtype=np.float32))
    assert terminated is True
    assert truncated is False
    assert crash_r <= -3.0
    assert env.is_hard_reset is True

    # Reset after crash: restart_session() must run BEFORE get_obs(), and prev_norm_car_position must reset to 0.001
    ctrl.events.clear()
    gs.obs_queue.append(dict(gs.default_raw, normalizedCarPosition=0.001))
    env.reset()
    restart_idx = ctrl.events.index(("restart_session",))
    obs_idx = ctrl.events.index(("get_obs",))
    assert restart_idx < obs_idx
    assert env.prev_norm_car_position == pytest.approx(0.001)

    # First step after reset must NOT get a fake +1.0 wraparound progress spike!
    gs.obs_queue.append(dict(gs.default_raw, normalizedCarPosition=0.0011))
    _, r_after_reset, _, _, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
    assert info["reward_breakdown"]["progress_reward"] < 0.6
    assert r_after_reset < 1.0

    # Reach episode_step_count=3 -> truncated=True, terminated=False
    env.step(np.array([0.0, 0.5], dtype=np.float32))
    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.5], dtype=np.float32))
    assert terminated is False
    assert truncated is True
    env.close()


def test_env_stuck_detection_triggers_on_track():
    """Verify stuck detection terminates even when num_wheels_off_track == 0."""
    ctrl = _DummyController()
    gs = _DummyGameState()
    env = AlienRLEnv(
        use_vision=False,
        stuck_timeout_s=0.02,
        episode_step_count=100,
        controller=ctrl,
        game_state=gs,
    )
    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    time.sleep(0.04)
    _, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))

    assert info["stuck"] is True
    assert terminated is True
    assert truncated is False
    assert reward == pytest.approx(env.reward_config.stuck_penalty)
    env.close()


def test_gamestate_bgr_to_rgb_and_tyres_bounds():
    """Verify BGR->RGB transform, 3-ch get_cv2_frame, and out-of-range tyres clipping."""
    # Pure Blue in BGR = (255, 0, 0); after BGR->RGB, Red channel (index 0) must be 0, Blue (index 2) ~ 1.0
    bgr_blue = np.zeros((720, 1280, 3), dtype=np.uint8)
    bgr_blue[:, :, 0] = 255

    for transform_cls in (BonnetTransform, BumperTransform):
        out = transform_cls()([bgr_blue])
        assert out.shape == (1, 3, 84, 84)
        assert out[0, 0].mean() < 0.05
        assert out[0, 2].mean() > 0.95

    gs = GameState(
        use_vision=True,
        telemetry=_DummyTelemetry(tyres_out=99, status=3, packet_id=10),
        frame_stack=_DummyFrameStack(bgr_blue),
    )
    cv2_frame = gs.get_cv2_frame()
    assert cv2_frame.shape == (720, 1280, 3)

    fs, tel, raw = gs.get_obs()
    assert fs.shape == (4, 3, 84, 84)
    assert tel.shape == (18,)
    assert tel.dtype == np.float32
    assert tel[-1] == pytest.approx(1.0)  # Clipped to index 4
    assert raw["paused"] is True  # AC_PAUSE == 3
    gs.close()
