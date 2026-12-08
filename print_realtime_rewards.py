import json
import os
import socket

import keyboard


def receive_data(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind((host, port))
        s.settimeout(0.5)
        while True:
            if keyboard.is_pressed("q"):
                print("Stopping.")
                break

            try:
                data, _addr = s.recvfrom(4096)
            except TimeoutError:
                continue

            message = json.loads(data.decode("utf-8"))

            os.system("cls")
            for key, value in message.items():
                label = key.replace("_", " ").title()
                if isinstance(value, (int, float)):
                    print(f"{label}: {value:.2f}")
                else:
                    print(f"{label}: {value}")


if __name__ == "__main__":
    os.system("cls")
    print("Listening for input...")
    receive_data("localhost", 12345)
