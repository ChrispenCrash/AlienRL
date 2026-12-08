import os
import time
from math import degrees

import keyboard

from AlienEnv.telemetry import AC_PAUSE, TelemetryData


def main():
    telemetry = TelemetryData()

    last_packet_id = None

    max_x_vel = 0.0
    max_z_vel = 0.0
    max_y_vel = 0.0

    max_x_acc = 0.0
    max_z_acc = 0.0
    max_y_acc = 0.0

    try:
        while True:
            if (telemetry.graphics.status == AC_PAUSE) or (telemetry.graphics.packetId == last_packet_id):
                print("Game is paused")
            else:
                last_packet_id = telemetry.graphics.packetId
                completedLaps = telemetry.graphics.completedLaps
                print(telemetry.graphics.packetId)
                print(f"Car Model: {telemetry.static.carModel}")
                print(f"Track: {telemetry.static.track}")
                print(f"Position: {telemetry.graphics.position}")
                print(f"Current Lap: {completedLaps + 1}")
                print()

                if telemetry.physics.numberOfTyresOut >= 3:
                    print("Car is off the track!")

                print()
                print(f"Speed in km/h: {round(telemetry.physics.speedKmh, 2)}")
                print(f"RPM: {round(telemetry.physics.rpms, 2)}")
                print(f"Gear: {telemetry.physics.gear}")

                print()
                print(f"Steer_angle: {round(telemetry.physics.steerAngle, 4)}")
                print(f"Throttle: {round(telemetry.physics.gas, 4)}")
                print(f"Brake: {round(telemetry.physics.brake, 4)}")

                print()
                print("Car Coordinates: ")
                x, z, y = list(telemetry.graphics.carCoordinates)
                print(f"x: {round(x, 2)}")
                print(f"y: {round(-1 * y, 2)}")
                print(f"z: {round(z, 2)}")

                print()
                print("Wheel Slip: ")
                fl, fr, rl, rr = list(telemetry.physics.wheelSlip)
                print(f"Front left: {round(fl, 4)}")
                print(f"Front right: {round(fr, 4)}")
                print(f"Rear left: {round(rl, 4)}")
                print(f"Rear right: {round(rr, 4)}")

                print()
                _, _, _, _, centre = list(telemetry.physics.carDamage)
                print(f"Car Damage: {centre}")

                print()
                print("Local Velocity: ")
                x_vel, z_vel, y_vel = telemetry.physics.localVelocity
                if abs(x_vel) > abs(max_x_vel):
                    max_x_vel = x_vel
                if abs(y_vel) > abs(max_y_vel):
                    max_y_vel = y_vel
                if abs(z_vel) > abs(max_z_vel):
                    max_z_vel = z_vel
                print(f"x: {round(max_x_vel, 4)}")
                print(f"y: {round(max_y_vel, 4)}")
                print(f"z: {round(max_z_vel, 4)}")

                print()
                print("Local Acceleration: ")
                x_acc, z_acc, y_acc = telemetry.physics.accG
                if abs(x_acc) > abs(max_x_acc):
                    max_x_acc = x_acc
                if abs(y_acc) > abs(max_y_acc):
                    max_y_acc = y_acc
                if abs(z_acc) > abs(max_z_acc):
                    max_z_acc = z_acc
                print(f"x: {round(max_x_acc, 4)}")
                print(f"y: {round(max_y_acc, 4)}")
                print(f"z: {round(max_z_acc, 4)}")

                print()
                print(f"Heading in rad: {round(telemetry.physics.heading, 4)}")
                print(f"Heading in degrees: {round(degrees(telemetry.physics.heading), 2)}")
                print(f"Pitch: {round(telemetry.physics.pitch, 4)}")
                print(f"Roll: {round(telemetry.physics.roll, 4)}")

                print()
                print(f"Current Lap Time: {telemetry.graphics.currentTime}")
                print(f"Last Lap Time: {telemetry.graphics.lastTime}")
                print(
                    f"Current Sector Index: {telemetry.graphics.currentSectorIndex + 1}/{telemetry.static.sectorCount}"
                )
                print()
                print(f"Normalized Car Position: {telemetry.graphics.normalizedCarPosition}")
                print(f"Number of tyres out: {telemetry.physics.numberOfTyresOut}")

                print()
                fl_wear, fr_wear, rl_wear, rr_wear = list(telemetry.physics.tyreWear)
                print(f"Front left: {round(fl_wear, 4)}")
                print(f"Front right: {round(fr_wear, 4)}")
                print(f"Rear left: {round(rl_wear, 4)}")
                print(f"Rear right: {round(rr_wear, 4)}")

            if keyboard.is_pressed("q"):
                print("Stopped.")
                break

            time.sleep(0.1)
            os.system("cls")
    finally:
        telemetry.close()


if __name__ == "__main__":
    main()
