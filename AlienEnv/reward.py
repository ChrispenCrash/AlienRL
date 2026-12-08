"""Single source of truth for AlienRL reward calculation."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    """Configuration for AlienRL step and terminal rewards.

    The reward structure resolves the "fear of driving" problem in the original
    environment:
    - Forward progress along the track is the dominant positive signal (up to
      ``max_progress_reward`` via a smooth ``tanh`` curve), supplemented by a
      heading-aligned speed bonus so the agent is incentivized to carry speed
      rather than creep or sit stationary.
    - Standing still or creeping below ``idle_speed_threshold_kmh`` incurs
      ``idle_penalty``, preventing the agent from gaming zero-penalty idling.
    - Off-track, centreline, wheel-slip, and reverse-heading penalties are kept
      proportional and bounded so minor corrections do not overwhelm forward
      progress.
    - Crash and stuck penalties remain severe and unclipped by using a lower
      ``min_reward`` bound (``-6.0`` instead of ``-2.0``) and applying crash
      penalties at every step count, ensuring crashes are never erased by clip
      saturation or early-step exemptions.
    """

    progress_scale: float = 5000.0
    max_progress_reward: float = 1.0
    reverse_progress_penalty_cap: float = -0.5
    speed_bonus_weight: float = 0.25
    max_speed_kmh: float = 285.0
    idle_speed_threshold_kmh: float = 2.0
    idle_penalty: float = -0.2
    reverse_heading_penalty: float = 0.5
    centreline_penalty_weight: float = 0.05
    centreline_norm_m: float = 6.0
    off_track_penalties: tuple[float, ...] = (0.0, -0.05, -0.15, -0.40, -0.80)
    wheel_slip_threshold: float = 1.5
    wheel_slip_scale: float = 5.0
    wheel_slip_penalty_weight: float = 0.1
    wheel_slip_min_speed_kmh: float = 5.0
    crash_base_penalty: float = -3.0
    crash_speed_penalty: float = -2.0
    stuck_penalty: float = -3.0
    min_reward: float = -6.0
    max_reward: float = 2.0


def unwrap_progress(current_pos: float, prev_pos: float | None) -> float:
    """Compute signed normalized track progress across the 0.0/1.0 wraparound.

    Args:
        current_pos: Current normalized track position in ``[0.0, 1.0)``.
        prev_pos: Previous normalized track position, or ``None`` on first step.

    Returns:
        Signed progress delta in ``[-0.5, 0.5]``.
    """
    if prev_pos is None:
        return 0.0

    diff = float(current_pos) - float(prev_pos)
    if diff < -0.5:
        diff += 1.0
    elif diff > 0.5:
        diff -= 1.0
    return float(diff)


_DEFAULT_REWARD_CONFIG = RewardConfig()


def compute_reward(
    raw_telemetry: dict,
    prev_norm_car_position: float | None,
    theta_deg: float,
    dist_to_centreline_m: float,
    config: RewardConfig = _DEFAULT_REWARD_CONFIG,
) -> tuple[float, bool, dict[str, float]]:
    """Compute step reward, crash flag, and component breakdown from telemetry.

    Args:
        raw_telemetry: Raw telemetry dictionary for the current step.
        prev_norm_car_position: Previous ``normalizedCarPosition`` or ``None``.
        theta_deg: Signed heading error relative to forward track direction in degrees.
        dist_to_centreline_m: Distance from the track centreline in metres.
        config: Reward hyperparameters.

    Returns:
        Tuple of ``(total_reward, crashed, breakdown_dict)``.
    """
    speed = float(raw_telemetry.get("speed", 0.0))
    current_pos = float(raw_telemetry.get("normalizedCarPosition", 0.0))
    tyres_off_track = int(np.clip(raw_telemetry.get("num_wheels_off_track", 0), 0, 4))
    car_damage = float(raw_telemetry.get("car_damage", 0.0))

    progress = unwrap_progress(current_pos, prev_norm_car_position)
    scaled_progress = progress * config.progress_scale
    if scaled_progress >= 0.0:
        progress_reward = config.max_progress_reward * math.tanh(scaled_progress)
    else:
        progress_reward = abs(config.reverse_progress_penalty_cap) * math.tanh(
            scaled_progress
        )

    crashed = car_damage > 0.0
    cos_theta = math.cos(math.radians(theta_deg))
    speed_ratio = min(max(speed, 0.0) / config.max_speed_kmh, 1.0)
    speed_reward = (
        config.speed_bonus_weight * speed_ratio * max(0.0, cos_theta)
        if (tyres_off_track <= 2 and not crashed)
        else 0.0
    )

    idle_penalty = (
        config.idle_penalty if speed < config.idle_speed_threshold_kmh else 0.0
    )
    orientation_penalty = config.reverse_heading_penalty * min(0.0, cos_theta)
    centreline_penalty = -config.centreline_penalty_weight * min(
        abs(dist_to_centreline_m) / config.centreline_norm_m, 1.0
    )
    on_track_reward = config.off_track_penalties[tyres_off_track]

    fl_ws = float(raw_telemetry.get("fl_ws", 0.0))
    fr_ws = float(raw_telemetry.get("fr_ws", 0.0))
    rl_ws = float(raw_telemetry.get("rl_ws", 0.0))
    rr_ws = float(raw_telemetry.get("rr_ws", 0.0))
    max_slip = max(abs(fl_ws), abs(fr_ws), abs(rl_ws), abs(rr_ws))
    if (
        speed > config.wheel_slip_min_speed_kmh
        and max_slip > config.wheel_slip_threshold
    ):
        slip_penalty = -config.wheel_slip_penalty_weight * math.tanh(
            (max_slip - config.wheel_slip_threshold) / config.wheel_slip_scale
        )
    else:
        slip_penalty = 0.0

    if crashed:
        car_damage_penalty = (
            config.crash_base_penalty + config.crash_speed_penalty * speed_ratio
        )
    else:
        car_damage_penalty = 0.0

    raw_total = (
        progress_reward
        + speed_reward
        + idle_penalty
        + orientation_penalty
        + centreline_penalty
        + on_track_reward
        + slip_penalty
        + car_damage_penalty
    )
    total_reward = float(max(config.min_reward, min(config.max_reward, raw_total)))

    breakdown: dict[str, float] = {
        "progress_reward": float(progress_reward),
        "speed_reward": float(speed_reward),
        "idle_penalty": float(idle_penalty),
        "orientation_penalty": float(orientation_penalty),
        "centreline_penalty": float(centreline_penalty),
        "on_track_reward": float(on_track_reward),
        "slip_penalty": float(slip_penalty),
        "car_damage_penalty": float(car_damage_penalty),
        "total": total_reward,
    }
    return float(total_reward), crashed, breakdown
