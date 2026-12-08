import datetime
import time
from pathlib import Path

import keyboard
import pandas as pd

from AlienEnv.telemetry import TelemetryData


def main():
    timestamps = []

    x_coords = []
    y_coords = []
    z_coords = []

    gears = []
    speeds = []
    headings = []

    normalized_car_positions = []
    wheels_off_track = []
    off_tracks = []

    fl_wheel_slip = []
    fr_wheel_slip = []
    rl_wheel_slip = []
    rr_wheel_slip = []

    fl_suspension_travel = []
    fr_suspension_travel = []
    rl_suspension_travel = []
    rr_suspension_travel = []

    force_feedback = []

    info = TelemetryData()

    print("Press 'q' to stop recording.")
    print("Collecting telemetry...")

    try:
        while True:
            timestamps.append(datetime.datetime.now())

            x, z, y = list(info.graphics.carCoordinates)
            x_coords.append(x)
            y_coords.append(-1 * y)
            z_coords.append(z)

            gears.append(info.physics.gear)
            speeds.append(info.physics.speedKmh)
            headings.append(info.physics.heading)

            force_feedback.append(info.physics.finalFF)

            normalized_car_positions.append(info.graphics.normalizedCarPosition)
            number_of_wheels_off_track = info.physics.numberOfTyresOut
            wheels_off_track.append(number_of_wheels_off_track)
            off_tracks.append(number_of_wheels_off_track >= 3)

            fl, fr, rl, rr = list(info.physics.wheelSlip)
            fl_wheel_slip.append(fl)
            fr_wheel_slip.append(fr)
            rl_wheel_slip.append(rl)
            rr_wheel_slip.append(rr)

            fl_sus, fr_sus, rl_sus, rr_sus = list(info.physics.suspensionTravel)
            fl_suspension_travel.append(fl_sus)
            fr_suspension_travel.append(fr_sus)
            rl_suspension_travel.append(rl_sus)
            rr_suspension_travel.append(rr_sus)

            if keyboard.is_pressed("q"):
                print("...stopped.\n")
                break

            time.sleep(0.1)
    finally:
        info.close()

    print("Saving telemetry...", end="")
    telemetry_df = pd.DataFrame(
        {
            "timestamps": timestamps,
            "x_coords": x_coords,
            "y_coords": y_coords,
            "z_coords": z_coords,
            "gears": gears,
            "speeds": speeds,
            "headings": headings,
            "force_feedback": force_feedback,
            "normalizedCarPositions": normalized_car_positions,
            "wheels_off_track": wheels_off_track,
            "off_track": off_tracks,
            "fl_wheel_slip": fl_wheel_slip,
            "fr_wheel_slip": fr_wheel_slip,
            "rl_wheel_slip": rl_wheel_slip,
            "rr_wheel_slip": rr_wheel_slip,
            "fl_suspension_travel": fl_suspension_travel,
            "fr_suspension_travel": fr_suspension_travel,
            "rl_suspension_travel": rl_suspension_travel,
            "rr_suspension_travel": rr_suspension_travel,
        }
    )

    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / f"wheelslip_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    telemetry_df.to_excel(output_path, index=False)
    print(f"...saved to {output_path}.")


if __name__ == "__main__":
    main()
