import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyautogui  # noqa: F401 - Initializes Windows DPI awareness for MoveWindow
import win32gui
from scipy.spatial import cKDTree


def move_window_to_top_left(
    x: int = 0,
    y: int = 0,
    width: int = 1280,
    height: int = 720,
    window_name: str = "Assetto Corsa",
) -> None:
    """Move and resize the game window to the requested position and size."""
    window_handle = win32gui.FindWindow(None, window_name)

    left_padding = 11
    missing_width = 10  # Compensate for Windows frame borders
    missing_height = 11  # Compensate for Windows frame borders

    if window_handle:
        win32gui.MoveWindow(
            window_handle,
            x - left_padding,
            y,
            width + missing_width + 12,
            height + 45 + missing_height,
            True,
        )
    else:
        print(f"Window - {window_name} - not found")


def load_track_points(
    track_path: str | Path | None = None,
) -> list[tuple[int, float, float]]:
    """Load and order centreline track waypoints from parquet.

    Args:
        track_path: Optional path to track parquet file. Defaults to
            ``AlienEnv/data/track_points4.parquet``.

    Returns:
        List of ``(order, x, y)`` tuples sorted ascending by ``order``.
    """
    path = (
        Path(track_path)
        if track_path is not None
        else Path(__file__).resolve().parent / "data" / "track_points4.parquet"
    )
    df = pd.read_parquet(path).sort_values("order", ascending=True)
    return [
        (int(order), float(x), float(y))
        for order, x, y in zip(
            df["order"], df["x_coords"], df["y_coords"], strict=True
        )
    ]


def _point_to_segment_dist_sq(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> float:
    """Return squared Euclidean distance from point ``p`` to segment ``[a, b]``."""
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq == 0.0:
        diff = p - a
        return float(np.dot(diff, diff))
    t = float(np.clip(np.dot(p - a, ab) / ab_len_sq, 0.0, 1.0))
    proj = a + t * ab
    diff = p - proj
    return float(np.dot(diff, diff))


class TrackGeometry:
    """Spatial index over closed-loop track centreline waypoints."""

    def __init__(
        self, track_points: list[tuple[int, float, float]] | None = None
    ) -> None:
        raw_points = load_track_points() if track_points is None else track_points
        sorted_points = sorted(raw_points, key=lambda pt: pt[0])
        if len(sorted_points) < 2:
            raise ValueError("TrackGeometry requires at least 2 track points.")

        self.track_points = [
            (int(order), float(x), float(y)) for order, x, y in sorted_points
        ]
        self.points = np.array(
            [(x, y) for _, x, y in self.track_points], dtype=np.float64
        )
        self.n = len(self.track_points)
        self._tree = cKDTree(self.points)

    def nearest_segment(
        self, position: tuple[float, float]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the closest track segment ``(point1, point2)`` in forward order.

        Handles closed-circuit wraparound between index ``N - 1`` and ``0`` so
        road direction never inverts across the start/finish line.
        """
        pos = np.asarray(position, dtype=np.float64)
        _, idx = self._tree.query(pos)
        idx_int = int(idx)

        if self.n == 2:
            return (
                (float(self.points[0, 0]), float(self.points[0, 1])),
                (float(self.points[1, 0]), float(self.points[1, 1])),
            )

        prev_idx = (idx_int - 1) % self.n
        next_idx = (idx_int + 1) % self.n

        p_prev = self.points[prev_idx]
        p_curr = self.points[idx_int]
        p_next = self.points[next_idx]

        d2_prev = _point_to_segment_dist_sq(pos, p_prev, p_curr)
        d2_next = _point_to_segment_dist_sq(pos, p_curr, p_next)

        if d2_prev < d2_next:
            p1, p2 = p_prev, p_curr
        else:
            p1, p2 = p_curr, p_next

        return (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))

    def orientation_and_distance(
        self, position: tuple[float, float], car_heading_rad: float
    ) -> tuple[float, float]:
        """Return ``(theta_deg, dist_to_centreline_m)`` at ``position``."""
        point1, point2 = self.nearest_segment(position)
        theta_deg = float(get_difference_in_degrees(car_heading_rad, point1, point2))
        dist_to_centreline_m = float(dist_to_line(point1, point2, position))
        return theta_deg, dist_to_centreline_m


_TRACK_GEOMETRY_CACHE: dict[
    tuple[int, int, tuple[float, float], tuple[float, float]], TrackGeometry
] = {}


def get_nearest_points(track_points, position, n=2):
    """Return the nearest forward-ordered track segment ``(point1, point2)``."""
    if n != 2:
        raise ValueError("get_nearest_points only supports n=2")

    cache_key = (
        id(track_points),
        len(track_points),
        (float(track_points[0][1]), float(track_points[0][2])),
        (float(track_points[-1][1]), float(track_points[-1][2])),
    )
    geom = _TRACK_GEOMETRY_CACHE.get(cache_key)
    if geom is None:
        if len(_TRACK_GEOMETRY_CACHE) >= 16:
            _TRACK_GEOMETRY_CACHE.clear()
        geom = TrackGeometry(track_points)
        _TRACK_GEOMETRY_CACHE[cache_key] = geom

    return geom.nearest_segment(position)


def get_line_direction_degrees(point1, point2):
    """Return the angle in degrees of the directed segment from point1 to point2."""
    dx, dy = point2[0] - point1[0], point2[1] - point1[1]
    return math.degrees(math.atan2(dy, dx))


def get_difference_in_degrees(car_heading_rad, point1, point2):
    """Return signed heading error in degrees normalized to ``[-180, 180)``."""
    car_heading_deg = math.degrees(car_heading_rad)
    road_direction_deg = get_line_direction_degrees(point1, point2)
    difference = road_direction_deg - car_heading_deg
    return (difference + 180) % 360 - 180


def correct_heading(heading):
    """Convert Assetto Corsa heading radians to track coordinate frame."""
    flipped_heading = heading * -1
    corrected_heading = flipped_heading - math.pi / 2
    if corrected_heading < -math.pi:
        corrected_heading += 2 * math.pi
    elif corrected_heading > math.pi:
        corrected_heading -= 2 * math.pi
    return corrected_heading


def dist_to_line(point1, point2, car_coord):
    """Return perpendicular distance from ``car_coord`` to line ``point1 -> point2``."""
    dx = point2[0] - point1[0]
    dy = point2[1] - point1[1]
    seg_len = math.hypot(dx, dy)
    if seg_len == 0.0:
        return math.hypot(car_coord[0] - point1[0], car_coord[1] - point1[1])
    cross = abs(dx * (point1[1] - car_coord[1]) - (point1[0] - car_coord[0]) * dy)
    return float(cross / seg_len)


class ActionSmoother:
    """Exponential moving average smoother with clipping for continuous actions."""

    def __init__(
        self,
        alpha: float = 0.8,
        clip_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        self.alpha = float(alpha)
        self.clip_range = (float(clip_range[0]), float(clip_range[1]))
        self.prev_action: np.ndarray | None = None

    def smooth(self, action) -> np.ndarray:
        """Clip ``action`` to ``clip_range`` and blend with previous smoothed action."""
        action_arr = np.clip(
            np.asarray(action, dtype=np.float32),
            self.clip_range[0],
            self.clip_range[1],
        ).astype(np.float32)
        if self.prev_action is None:
            self.prev_action = action_arr.copy()
            return action_arr

        smoothed_action = self.alpha * self.prev_action + (1.0 - self.alpha) * action_arr
        smoothed_action = np.clip(
            smoothed_action, self.clip_range[0], self.clip_range[1]
        ).astype(np.float32)
        self.prev_action = smoothed_action.copy()
        return smoothed_action

    def reset(self) -> None:
        """Clear smoothing history at episode boundaries."""
        self.prev_action = None
