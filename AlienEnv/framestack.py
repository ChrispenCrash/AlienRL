import threading
import time
from collections import deque

import cv2
import numpy as np
import win32con
import win32gui
import win32ui

from AlienEnv.config import GAME_FPS, HEIGHT, WIDTH
from AlienEnv.utils import move_window_to_top_left


def get_frame():
    hwin = win32gui.GetDesktopWindow()
    hwindc = None
    srcdc = None
    memdc = None
    bmp = None
    try:
        hwindc = win32gui.GetWindowDC(hwin)
        srcdc = win32ui.CreateDCFromHandle(hwindc)
        memdc = srcdc.CreateCompatibleDC()
        bmp_obj = win32ui.CreateBitmap()
        bmp_obj.CreateCompatibleBitmap(srcdc, WIDTH, HEIGHT)
        bmp = bmp_obj
        memdc.SelectObject(bmp)
        memdc.BitBlt((0, 0), (WIDTH, HEIGHT), srcdc, (0, 45), win32con.SRCCOPY)

        signed_ints_array = bmp.GetBitmapBits(True)
        img = np.frombuffer(signed_ints_array, dtype="uint8")
        img.shape = (HEIGHT, WIDTH, 4)

        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    finally:
        if srcdc is not None:
            srcdc.DeleteDC()
        if memdc is not None:
            memdc.DeleteDC()
        if hwindc is not None:
            win32gui.ReleaseDC(hwin, hwindc)
        if bmp is not None:
            win32gui.DeleteObject(bmp.GetHandle())


class FrameStack:
    def __init__(self, framestack_skip=4, framestack_size=4):
        # Resizing issue fixed, pyautogui must be imported for DPI awareness
        import pyautogui  # noqa: F401

        move_window_to_top_left(x=-5, y=0, width=WIDTH, height=HEIGHT)

        self.deque_size = framestack_skip * (framestack_size - 1) + 1
        self.frames = deque(maxlen=self.deque_size)

        self.framestack_skip = framestack_skip
        self.frame_time = 1.0 / GAME_FPS

        self.lock = threading.Lock()

        self.stop_event = threading.Event()
        self.frame_available = threading.Event()
        self.framestack_full = threading.Event()

        self.frame_counter = 0
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            frame = get_frame()
            with self.lock:
                self.frames.appendleft(frame)
                self.frame_counter += 1
                self.frame_available.set()
                if len(self.frames) == self.deque_size:
                    self.framestack_full.set()  # Signal that the framestack is full
            next_tick += self.frame_time
            remaining = max(0.0, next_tick - time.perf_counter())
            if remaining > 0.0:
                time.sleep(remaining)
            elif time.perf_counter() - next_tick > self.frame_time:
                next_tick = time.perf_counter()

    def get_latest_frame(self):
        # Ensure at least one frame in the queue
        self.frame_available.wait()
        with self.lock:
            return self.frames[0].copy()

    def get_framestack(self):
        self.framestack_full.wait()  # Wait until the framestack is full
        with self.lock:
            indices = range(0, self.deque_size, self.framestack_skip)
            return np.stack([self.frames[i] for i in indices], axis=0)

    @property
    def frame_count(self):
        return self.frame_counter

    def stop(self):
        self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join()
