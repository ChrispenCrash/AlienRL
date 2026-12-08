"""Offline unit tests for AlienEnv reward shaping and progress unwrapping."""

import pytest

from AlienEnv.reward import RewardConfig, compute_reward, unwrap_progress


def _base_telemetry(**overrides) -> dict:
    data = {
        "speed": 150.0,
        "normalizedCarPosition": 0.1005,
        "num_wheels_off_track": 0,
        "car_damage": 0.0,
        "fl_ws": 0.1,
        "fr_ws": 0.1,
        "rl_ws": 0.1,
        "rr_ws": 0.1,
    }
    data.update(overrides)
    return data


def test_driving_fast_beats_slow_beats_idle():
    """Solve fear-of-driving: clean fast driving > slow driving > sitting idle."""
    fast_r, fast_crash, _ = compute_reward(
        _base_telemetry(speed=200.0, normalizedCarPosition=0.1004),
        prev_norm_car_position=0.1000,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
    )
    slow_r, slow_crash, _ = compute_reward(
        _base_telemetry(speed=40.0, normalizedCarPosition=0.1001),
        prev_norm_car_position=0.1000,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
    )
    idle_r, idle_crash, _ = compute_reward(
        _base_telemetry(speed=0.0, normalizedCarPosition=0.1000),
        prev_norm_car_position=0.1000,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
    )

    assert not fast_crash and not slow_crash and not idle_crash
    assert fast_r > slow_r > 0.0 > idle_r


def test_orientation_reward_uses_true_cos_no_72_deg_periodicity():
    """Regression test: 72 deg and 144 deg must NOT get the same reward as 0 deg."""
    r_0, _, b_0 = compute_reward(
        _base_telemetry(speed=120.0, normalizedCarPosition=0.2002),
        prev_norm_car_position=0.2000,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
    )
    r_72, _, b_72 = compute_reward(
        _base_telemetry(speed=120.0, normalizedCarPosition=0.2002),
        prev_norm_car_position=0.2000,
        theta_deg=72.0,
        dist_to_centreline_m=0.0,
    )
    r_144, _, b_144 = compute_reward(
        _base_telemetry(speed=120.0, normalizedCarPosition=0.2002),
        prev_norm_car_position=0.2000,
        theta_deg=144.0,
        dist_to_centreline_m=0.0,
    )

    assert r_0 > r_72 > r_144
    assert b_144["orientation_penalty"] < 0.0
    assert b_72["speed_reward"] < b_0["speed_reward"]


def test_unwrap_progress_across_finish_line():
    """Verify start/finish wraparound yields small positive forward delta."""
    forward = unwrap_progress(0.0005, 0.9995)
    backward = unwrap_progress(0.9995, 0.0005)

    assert forward == pytest.approx(0.001)
    assert backward == pytest.approx(-0.001)

    r_wrap, _, b_wrap = compute_reward(
        _base_telemetry(speed=180.0, normalizedCarPosition=0.0002),
        prev_norm_car_position=0.9999,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
    )
    assert b_wrap["progress_reward"] > 0.0
    assert r_wrap > 0.0


def test_crash_penalty_is_not_clipped_to_minus_two():
    """Crash penalty must remain severe ([-5, -3]) and apply regardless of step count."""
    cfg = RewardConfig()
    slow_crash_r, crashed_slow, b_slow = compute_reward(
        _base_telemetry(speed=0.0, normalizedCarPosition=0.1, car_damage=5.0),
        prev_norm_car_position=0.1,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
        config=cfg,
    )
    fast_crash_r, crashed_fast, b_fast = compute_reward(
        _base_telemetry(speed=285.0, normalizedCarPosition=0.1, car_damage=10.0),
        prev_norm_car_position=0.1,
        theta_deg=0.0,
        dist_to_centreline_m=0.0,
        config=cfg,
    )

    assert crashed_slow and crashed_fast
    assert -5.5 <= slow_crash_r <= -3.0
    assert -6.0 <= fast_crash_r <= -5.0
    assert fast_crash_r < slow_crash_r < -2.0
    assert b_fast["car_damage_penalty"] == pytest.approx(-5.0)
    assert b_slow["car_damage_penalty"] == pytest.approx(-3.0)
