from math import radians
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

import AlienEnv.config as cfg
from AlienEnv.framestack import FrameStack
from AlienEnv.telemetry import AC_PAUSE, TelemetryData
from AlienEnv.utils import (
    correct_heading,
    dist_to_line,
    get_difference_in_degrees,
    get_nearest_points,
)

try:
    from AlienEnv.utils import TrackGeometry
except ImportError:
    TrackGeometry = None


class _CropFrameTransform:
    """Shared BGR-to-RGB crop, resize, and tensor conversion for camera frames."""

    def __init__(self, mean, std, bottom_crop: int | None = None):
        self.resize = transforms.Resize((84, 84))
        self.normalize = transforms.Normalize(mean=mean, std=std)
        self.to_tensor = transforms.ToTensor()
        self._bottom_crop = bottom_crop

    def __call__(self, frames):
        result = []
        for frame in frames:
            rgb_frame = cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            width, height = pil_image.size
            bottom = height if self._bottom_crop is None else self._bottom_crop
            pil_image = pil_image.crop((0, height // 2, width, bottom))

            resized_pil_image = self.resize(pil_image)
            tensor = self.to_tensor(resized_pil_image)
            result.append(tensor.numpy())

        return np.stack(result)


class BumperTransform(_CropFrameTransform):
    def __init__(self):
        super().__init__(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            bottom_crop=None,
        )


class BonnetTransform(_CropFrameTransform):
    def __init__(self):
        super().__init__(
            mean=[0.5, 0.5, 0.5],
            std=[0.228, 0.228, 0.228],
            bottom_crop=600,
        )


class GameState:
    def __init__(
        self,
        use_vision: bool = True,
        telemetry=None,
        frame_stack=None,
        track_path=None,
    ):
        self.x = 0  # Start at x=0
        self.y = 45  # Start at y=45 for 4k monitor, 31 otherwise
        self.width = 1280
        self.height = 720
        self.use_vision = use_vision

        if frame_stack is not None:
            self.frame_stack = frame_stack
        elif use_vision:
            self.frame_stack = FrameStack(framestack_skip=4)
            self.frame_stack.start()
        else:
            self.frame_stack = None

        self.telemetry = telemetry if telemetry is not None else TelemetryData()

        self.preprocess = BonnetTransform()

        self.last_packet_id = None

        self.X_RANGE = cfg.MAX_X - cfg.MIN_X
        self.Y_RANGE = cfg.MAX_Y - cfg.MIN_Y
        self.Z_RANGE = cfg.MAX_Z - cfg.MIN_Z

        resolved_track_path = (
            Path(track_path)
            if track_path is not None
            else Path(__file__).resolve().parent / "data" / "track_points4.parquet"
        )
        self.df = pd.read_parquet(resolved_track_path)
        self.df["order"] = self.df["order"].astype(int)
        self.df = self.df.sort_values("order").reset_index(drop=True)
        self.track_points = [
            (int(order), float(x_coord), float(y_coord))
            for order, x_coord, y_coord in self.df[
                ["order", "x_coords", "y_coords"]
            ].itertuples(index=False, name=None)
        ]

        self.track_geometry = (
            TrackGeometry(self.track_points) if TrackGeometry is not None else None
        )

    def _orientation_and_distance(self, car_coords, heading):
        if self.track_geometry is not None:
            return self.track_geometry.orientation_and_distance(car_coords, heading)
        point1, point2 = get_nearest_points(self.track_points, car_coords)
        theta_deg = float(get_difference_in_degrees(heading, point1, point2))
        dist_to_centreline = float(dist_to_line(point1, point2, car_coords))
        return theta_deg, dist_to_centreline

    def get_cv2_frame(self):
        if self.frame_stack is None:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        return self.frame_stack.get_latest_frame()

    def get_framestack(self):
        if not self.use_vision and self.frame_stack is None:
            return np.zeros((4, 3, 84, 84), dtype=np.float32)
        if self.frame_stack is None:
            return np.zeros((4, 3, 84, 84), dtype=np.float32)
        frames = self.frame_stack.get_framestack()
        return self.preprocess(frames)

    def get_raw_telemetry(self):
        packet_id = self.telemetry.graphics.packetId
        x, z, y = list(self.telemetry.graphics.carCoordinates)
        fl_ws, fr_ws, rl_ws, rr_ws = list(self.telemetry.physics.wheelSlip)
        fl_sus, fr_sus, rl_sus, rr_sus = list(self.telemetry.physics.suspensionTravel)
        _, _, _, _, centre = list(self.telemetry.physics.carDamage)

        is_paused = (self.telemetry.graphics.status == AC_PAUSE) or (
            packet_id == self.last_packet_id
        )
        self.last_packet_id = packet_id

        car_y = -1 * y
        heading = correct_heading(self.telemetry.physics.heading)
        car_coords = (x, car_y)
        theta_deg, dist_to_centreline = self._orientation_and_distance(
            car_coords, heading
        )

        return {
            "x": x,
            "y": car_y,
            "z": z,
            "speed": self.telemetry.physics.speedKmh,
            "heading": heading,
            "gear": self.telemetry.physics.gear,
            "steerAngle": self.telemetry.physics.steerAngle,
            "brake": self.telemetry.physics.brake,
            "gas": self.telemetry.physics.gas,
            "normalizedCarPosition": self.telemetry.graphics.normalizedCarPosition,
            "num_wheels_off_track": self.telemetry.physics.numberOfTyresOut,
            "car_damage": centre,
            "fl_ws": fl_ws,
            "fr_ws": fr_ws,
            "rl_ws": rl_ws,
            "rr_ws": rr_ws,
            "fl_sus": fl_sus,
            "fr_sus": fr_sus,
            "rl_sus": rl_sus,
            "rr_sus": rr_sus,
            "paused": is_paused,
            "theta_deg": theta_deg,
            "dist_to_centreline": dist_to_centreline,
        }

    def get_normalized_telemetry(self, raw_telemetry: dict | None = None):
        if raw_telemetry is not None:
            speed = raw_telemetry["speed"]
            steering_angle = raw_telemetry["steerAngle"]
            gas_brake = raw_telemetry["gas"] - raw_telemetry["brake"]
            fl_ws = raw_telemetry["fl_ws"]
            fr_ws = raw_telemetry["fr_ws"]
            rl_ws = raw_telemetry["rl_ws"]
            rr_ws = raw_telemetry["rr_ws"]
            fl_sus = raw_telemetry["fl_sus"]
            fr_sus = raw_telemetry["fr_sus"]
            rl_sus = raw_telemetry["rl_sus"]
            rr_sus = raw_telemetry["rr_sus"]
            theta_deg = raw_telemetry["theta_deg"]
            car_damage = raw_telemetry["car_damage"]
            num_wheels_off_track = raw_telemetry["num_wheels_off_track"]
        else:
            speed = self.telemetry.physics.speedKmh
            steering_angle = self.telemetry.physics.steerAngle
            gas_brake = self.telemetry.physics.gas - self.telemetry.physics.brake
            fl_ws, fr_ws, rl_ws, rr_ws = list(self.telemetry.physics.wheelSlip)
            fl_sus, fr_sus, rl_sus, rr_sus = list(
                self.telemetry.physics.suspensionTravel
            )
            car_x, _, car_y = list(self.telemetry.graphics.carCoordinates)
            car_heading = correct_heading(self.telemetry.physics.heading)
            theta_deg, _ = self._orientation_and_distance(
                (car_x, -1 * car_y), car_heading
            )
            _, _, _, _, car_damage = list(self.telemetry.physics.carDamage)
            num_wheels_off_track = self.telemetry.physics.numberOfTyresOut

        rads_from_centreline = radians(theta_deg)
        wall_contact = 1 if car_damage > 0 else 0

        norm_array = np.array(
            [
                max(speed, 0) / cfg.MAX_SPEED,
                steering_angle,
                gas_brake,
                np.clip((fl_ws - cfg.FL_WS_MEAN) / cfg.FL_WS_STD, -2, 2),
                np.clip((fr_ws - cfg.FR_WS_MEAN) / cfg.FR_WS_STD, -2, 2),
                np.clip((rl_ws - cfg.RL_WS_MEAN) / cfg.RL_WS_STD, -2, 2),
                np.clip((rr_ws - cfg.RR_WS_MEAN) / cfg.RR_WS_STD, -2, 2),
                np.clip(fl_sus, 0.05, 0.13) / 0.13,
                np.clip(fr_sus, 0.05, 0.13) / 0.13,
                np.clip(rl_sus, 0.06, 0.14) / 0.14,
                np.clip(rr_sus, 0.06, 0.14) / 0.14,
                rads_from_centreline,
                wall_contact,
            ],
            dtype=np.float32,
        )

        one_hot_tyres = np.zeros(5, dtype=np.float32)
        tyres_out = int(np.clip(num_wheels_off_track, 0, 4))
        one_hot_tyres[tyres_out] = 1.0

        return np.concatenate([norm_array, one_hot_tyres]).astype(np.float32)

    def get_obs(self):
        raw_telemetry = self.get_raw_telemetry()
        telemetry = self.get_normalized_telemetry(raw_telemetry)
        framestack = self.get_framestack()

        return framestack, telemetry, raw_telemetry

    def close(self):
        if self.frame_stack is not None:
            self.frame_stack.stop()
        if self.telemetry is not None:
            self.telemetry.close()
