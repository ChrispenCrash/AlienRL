import os
import time
from math import radians
from pathlib import Path
from time import sleep

import keyboard
import pandas as pd

from AlienEnv.reward import compute_reward
from AlienEnv.telemetry import AC_PAUSE, TelemetryData
from AlienEnv.utils import (
    correct_heading,
    dist_to_line,
    get_difference_in_degrees,
    get_nearest_points,
)


def main():
    telemetry = TelemetryData()

    last_packet_id = None
    prev_norm_car_position = None
    car_damage = 0.0
    crashed = False

    episode_length = 512
    episode_number = 1
    total_time_steps = 1
    episode_time_steps = 1
    episode_total_reward = 0.0
    last_episode_reward = 0.0
    print_episode = False

    track_path = Path(__file__).resolve().parent / "AlienEnv" / "data" / "track_points4.parquet"
    df = pd.read_parquet(track_path)
    df["order"] = df["order"].astype(int)
    track_points = [tuple(x) for x in df.values.tolist()]

    episode_start_time = time.time()
    last_episode_time = None

    try:
        while True:
            if (telemetry.graphics.status == AC_PAUSE) or (telemetry.graphics.packetId == last_packet_id):
                print("Game is paused")
            else:
                last_packet_id = telemetry.graphics.packetId

                speed = telemetry.physics.speedKmh
                tyres_off_track = telemetry.physics.numberOfTyresOut
                fl_ws, fr_ws, rl_ws, rr_ws = list(telemetry.physics.wheelSlip)
                fl_sus, fr_sus, rl_sus, rr_sus = list(telemetry.physics.suspensionTravel)
                _, _, _, _, centre = list(telemetry.physics.carDamage)
                car_damage = centre

                current_norm_position = telemetry.graphics.normalizedCarPosition
                if prev_norm_car_position is None:
                    prev_norm_car_position = current_norm_position

                car_x, car_z, car_y = list(telemetry.graphics.carCoordinates)
                car_y = -1 * car_y
                car_heading = correct_heading(telemetry.physics.heading)
                car_coords = (car_x, car_y)
                point1, point2 = get_nearest_points(track_points, car_coords)
                theta_deg = get_difference_in_degrees(car_heading, point1, point2)
                dist_to_centreline_m = dist_to_line(point1, point2, car_coords)

                raw_telemetry = {
                    "x": car_x,
                    "y": car_y,
                    "z": car_z,
                    "speed": speed,
                    "heading": car_heading,
                    "gear": telemetry.physics.gear,
                    "steerAngle": telemetry.physics.steerAngle,
                    "brake": telemetry.physics.brake,
                    "gas": telemetry.physics.gas,
                    "normalizedCarPosition": current_norm_position,
                    "num_wheels_off_track": tyres_off_track,
                    "car_damage": car_damage,
                    "fl_ws": fl_ws,
                    "fr_ws": fr_ws,
                    "rl_ws": rl_ws,
                    "rr_ws": rr_ws,
                    "fl_sus": fl_sus,
                    "fr_sus": fr_sus,
                    "rl_sus": rl_sus,
                    "rr_sus": rr_sus,
                    "paused": False,
                }

                total_reward, crashed, breakdown = compute_reward(
                    raw_telemetry,
                    prev_norm_car_position,
                    theta_deg,
                    dist_to_centreline_m,
                )

                episode_total_reward += total_reward

                if not print_episode:
                    print(
                        f"Episode: {episode_number}   Timesteps: {episode_time_steps}   "
                        f"Last episode reward: {last_episode_reward:.2f}"
                    )
                    print()
                    for key, value in breakdown.items():
                        label = key.replace("_", " ").title()
                        if isinstance(value, (int, float)):
                            print(f"{label}: {value:8.2f}")
                        else:
                            print(f"{label}: {value}")
                    if "total" not in breakdown:
                        print(f"Total: {total_reward:8.2f}")
                    print()
                    print(f"Distance from centreline (m): {dist_to_centreline_m:.2f}")
                    print(f"{theta_deg:.2f} degrees from centreline")
                    print(f"{radians(theta_deg):.2f} radians from centreline")
                    if last_episode_time is not None:
                        print(f"Last episode time: {last_episode_time:.2f} seconds")
                else:
                    print(f"Episode: {episode_number} | Total Reward: {episode_total_reward}")

                prev_norm_car_position = current_norm_position
                total_time_steps += 1
                episode_time_steps += 1

            if keyboard.is_pressed("q"):
                print("Stopped.")
                break

            sleep(0.05)

            if (total_time_steps % episode_length == 0) or crashed or car_damage > 0:
                episode_time_steps = 1
                episode_number += 1
                finish_time = time.time()
                last_episode_time = finish_time - episode_start_time
                episode_start_time = finish_time
                last_episode_reward = episode_total_reward
                if print_episode:
                    print(f"Episode: {episode_number} | Total Reward: {episode_total_reward}")
                if crashed or car_damage > 0:
                    print("Car damage detected!")
                episode_total_reward = 0.0
                crashed = False

            if not print_episode:
                os.system("cls")
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
