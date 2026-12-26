import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from perception.capture import open_source
from perception.tracker import IoUTracker


def draw_tracks(frame, tracks, names):
    lbl_margin = 3

    for track in tracks:
        x1, y1, x2, y2 = track.box
        label = f"{names[track.cls]} #{track.id}"
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color=(0, 0, 255),
        )

        label_size = cv2.getTextSize(
            label,  # labelsize in pixels
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            thickness=1,
        )
        lbl_w, lbl_h = label_size[0]  # label w and h
        lbl_w += 2 * lbl_margin  # add margins on both sides
        lbl_h += 2 * lbl_margin
        cv2.rectangle(
            frame,
            (x1, y1),  # plot label background
            (x1 + lbl_w, y1 - lbl_h),
            color=(0, 0, 255),
            thickness=-1,
        )

        cv2.putText(
            frame,
            label,
            (x1 + lbl_margin, y1 - lbl_margin),  # write label to the image
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.0,
            color=(255, 255, 255),
            thickness=1,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")  # "cpu" to compare
    args = parser.parse_args()

    model = YOLO(args.model)  # downloads the weights the first time
    cap = open_source(args.source)

    # buffering=1 writes each line immediately, so a crash keeps the log so far
    log_path = Path("logs") / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    log_path.parent.mkdir(exist_ok=True)
    log_file = open(log_path, "w", buffering=1)
    print(f"logging to {log_path}")
    frame_number = 0

    video_path = log_path.with_suffix(".mp4")
    video = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        cap.get(cv2.CAP_PROP_FPS) or 30,  # some cameras report 0
        (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        ),
    )
    if not video.isOpened():
        raise RuntimeError(f"Failed to open video for writing: {video_path}")
    print(f"saving video to {video_path}")

    start_time = time.perf_counter()
    prev_time = start_time
    fps = 0.0

    tracker = IoUTracker(max_missed=60)
    while True:
        ok, frame = cap.read()
        if not ok:
            print("read failed, stopping")
            break
        frame_number += 1

        start = time.perf_counter()
        result = model(frame, conf=args.conf, device=args.device, verbose=False)[0]
        end = time.perf_counter()
        inference_ms = (end - start) * 1000
        curr_time = time.perf_counter()
        instant_fps = 1.0 / (curr_time - prev_time)
        fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)
        prev_time = curr_time

        # Tracking
        classes = result.boxes.cls.tolist()
        bboxes = result.boxes.xyxy.tolist()
        detections: list[tuple[tuple[int, int, int, int], int]] = []

        for bbox, cls in zip(bboxes, classes):
            x1, y1, x2, y2 = (int(v) for v in bbox)
            detections.append(((x1, y1, x2, y2), int(cls)))
        tracks = tracker.update(detections=detections)

        confs = result.boxes.conf.tolist()
        record = {
            "frame": frame_number,
            "time_s": round(curr_time - start_time, 3),
            "inference_ms": round(inference_ms, 1),
            "fps": round(fps, 1),
            "detections": [
                {"class": model.names[cls], "conf": round(conf, 2), "box": box}
                for (box, cls), conf in zip(detections, confs)
            ],
            "tracks": [
                {"id": track.id, "class": model.names[track.cls], "box": track.box}
                for track in tracks
            ],
        }
        log_file.write(json.dumps(record) + "\n")

        draw_tracks(frame, tracks, model.names)
        cv2.putText(
            frame,
            f"Inference: {inference_ms:0.2f} ms | FPS: {fps:0.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_COMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        video.write(frame)
        cv2.imshow("frame", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    log_file.close()
    video.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
