import datetime

import cv2

from AlienEnv.config import OUTPUT_WINDOW_NAME
from AlienEnv.gamestate import GameState
from AlienEnv.utils import move_window_to_top_left

WIDTH, HEIGHT = (1280, 720)


def main():
    cv2.namedWindow(OUTPUT_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(OUTPUT_WINDOW_NAME, WIDTH, HEIGHT)

    fps_start_time = datetime.datetime.now()
    total_frames = 0

    move_window_to_top_left(x=-5, y=0, width=WIDTH, height=HEIGHT)

    gamestate = GameState()
    try:
        while True:
            frame = gamestate.get_cv2_frame()

            cv2.resizeWindow(OUTPUT_WINDOW_NAME, WIDTH, HEIGHT)
            cv2.putText(
                frame,
                "Press 'q' to quit",
                (WIDTH - 150, HEIGHT - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

            total_frames += 1
            elapsed_seconds = (datetime.datetime.now() - fps_start_time).total_seconds()
            fps = (total_frames / elapsed_seconds) if elapsed_seconds > 0 else 0.0
            fps_text = f"FPS: {fps:.2f}"

            cv2.putText(
                frame,
                fps_text,
                (WIDTH - 150, HEIGHT - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

            cv2.imshow(OUTPUT_WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        gamestate.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
