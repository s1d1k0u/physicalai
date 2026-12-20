import argparse
import time

import cv2


def open_source(source: str) -> cv2.VideoCapture:

    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {source}")
    return cap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    args = parser.parse_args()

    cap = open_source(args.source)
    frames = 0
    prev_time = time.perf_counter()
    fps = 0.0

    while True:
        # time.sleep(0.1)
        ok, frame = cap.read()
        if not ok:
            break

        if frames == 0:
            print(f"Shape: {frame.shape}, Dtype: {frame.dtype}")
            frames += 1

        curr_time = time.perf_counter()
        dt = curr_time - prev_time
        prev_time = curr_time

        if dt > 0:
            instant_fps = 1.0 / dt
            fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_COMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("frame", frame[:, :, ::-1])
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
