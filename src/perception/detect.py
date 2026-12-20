import argparse
import time

import cv2
from ultralytics import YOLO

from perception.capture import open_source


def draw_detections(frame, boxes, names):
    classes = boxes.cls.tolist()
    bboxes = boxes.xyxy.tolist()
    confs = boxes.conf.tolist()

    for bbox, cls, conf in zip(bboxes, classes, confs):
        class_label = names[int(cls)]
        label = f"{class_label}: {conf:0.2f}"
        lbl_margin = 3
        x1, y1, x2, y2 = (int(v) for v in bbox)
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
            (x1 + 3, y1 - 3),  # write label to the image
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

    prev_time = time.perf_counter()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("read failed, stopping")
            break

        start = time.perf_counter()
        result = model(frame, conf=args.conf, device=args.device, verbose=False)[0]
        end = time.perf_counter()
        inference_ms = (end - start) * 1000
        curr_time = time.perf_counter()
        instant_fps = 1.0 / (curr_time - prev_time)
        fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)
        prev_time = curr_time

        draw_detections(frame, result.boxes, model.names)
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

        cv2.imshow("frame", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
