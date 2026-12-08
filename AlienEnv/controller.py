import ctypes
from time import sleep

import pyautogui
import vgamepad as vg
import win32gui

# XUSB_GAMEPAD_DPAD_UP
# XUSB_GAMEPAD_DPAD_DOWN
# XUSB_GAMEPAD_DPAD_LEFT
# XUSB_GAMEPAD_DPAD_RIGHT
# XUSB_GAMEPAD_START
# XUSB_GAMEPAD_BACK
# XUSB_GAMEPAD_LEFT_THUMB
# XUSB_GAMEPAD_RIGHT_THUMB
# XUSB_GAMEPAD_LEFT_SHOULDER
# XUSB_GAMEPAD_RIGHT_SHOULDER
# XUSB_GAMEPAD_GUIDE
# XUSB_GAMEPAD_A
# XUSB_GAMEPAD_B
# XUSB_GAMEPAD_X
# XUSB_GAMEPAD_Y
KEYEVENTF_KEYDOWN = 0x0
KEYEVENTF_KEYUP = 0x2


class GameController:
    def __init__(self, window_name="Assetto Corsa", failsafe: bool = True):
        self.window_name = window_name
        pyautogui.FAILSAFE = failsafe
        self.gamepad = vg.VX360Gamepad()

    def _window_coords(self, rel_x: int, rel_y: int) -> tuple[int, int]:
        hwnd = win32gui.FindWindow(None, self.window_name)
        if hwnd:
            left, top, _, _ = win32gui.GetWindowRect(hwnd)
            return (left + rel_x, top + rel_y)
        return (rel_x, rel_y)

    def set_inputs(self, steering_angle=0.0, brake_throttle_pressure=0.0):
        steering_angle = float(max(-1.0, min(1.0, steering_angle)))
        brake_throttle_pressure = float(max(-1.0, min(1.0, brake_throttle_pressure)))

        throttle_pressure = max(0.0, brake_throttle_pressure)
        brake_pressure = max(0.0, -brake_throttle_pressure)

        # Set the steering angle, brake pressure, and gas
        self.gamepad.left_joystick_float(x_value_float=steering_angle, y_value_float=0.0)
        self.gamepad.left_trigger_float(value_float=brake_pressure)
        self.gamepad.right_trigger_float(value_float=throttle_pressure)
        self.gamepad.update()

    def reset_inputs(self):
        self.gamepad.reset()  # reset the gamepad to default state
        self.gamepad.update()

    def restart_session(self):
        self.reset_inputs()
        pyautogui.click(*self._window_coords(250, 25))
        sleep(0.5)
        ctypes.windll.user32.keybd_event(0x1B, 0, KEYEVENTF_KEYDOWN, 0)
        sleep(0.25)
        ctypes.windll.user32.keybd_event(0x1B, 0, KEYEVENTF_KEYUP, 0)
        sleep(1)
        pyautogui.click(*self._window_coords(645, 426))
        sleep(0.5)
        pyautogui.click(*self._window_coords(645, 426))
        sleep(1)
        pyautogui.click(*self._window_coords(49, 217))
        sleep(1)
        # click off the window
        pyautogui.click(*self._window_coords(647, 881))

    def pause_game(self):
        self.focus_window()
        sleep(0.25)
        ctypes.windll.user32.keybd_event(0x1B, 0, KEYEVENTF_KEYDOWN, 0)
        sleep(0.5)
        ctypes.windll.user32.keybd_event(0x1B, 0, KEYEVENTF_KEYUP, 0)
        pyautogui.click(*self._window_coords(647, 881))

    def focus_window(self):
        # use pyautogui to click on location instead of bringing window to front
        pyautogui.click(*self._window_coords(250, 25))

    def rewind_time(self, seconds=5):
        game_seconds = seconds / 5

        self.focus_window()
        ctypes.windll.user32.keybd_event(0x4A, 0, KEYEVENTF_KEYDOWN, 0)
        sleep(game_seconds)
        ctypes.windll.user32.keybd_event(0x4A, 0, KEYEVENTF_KEYUP, 0)

    def close(self):
        self.gamepad.reset()
        self.gamepad.update()
        del self.gamepad


if __name__ == "__main__":
    game_controller = GameController()

    for i in range(5):
        print(f"{5-i}...")
        sleep(1)

    game_controller.rewind_time(seconds=5)