# Perception

Detects objects in a webcam or video stream and gives each one an ID that follows it from frame to frame.

![Cars on a highway, each with a box and an ID that stays the same as they move](docs/demo.gif)

Detection uses a pretrained YOLO11 model. The box drawing and the IoU tracker are written from scratch.

## Run

Requires [uv](https://docs.astral.sh/uv/). PyTorch is installed from the CUDA 12.6 builds, which still support older GPUs such as the GTX 1050 Ti.

```bash
uv run python -m perception.capture                      # camera only, with FPS
uv run python -m perception.detect                       # detection + tracking on the webcam
uv run python -m perception.detect --source video.mp4    # on a video file
uv run pytest
```

Options for `detect`: `--model yolo11s.pt`, `--conf 0.25`, `--device cpu`. Press `q` to quit.

Every `detect` run saves two files in `logs/`, named by date and time:

- `.jsonl`: one JSON line per frame, with timing, raw detections with confidence, and tracks with their IDs
- `.mp4`: the annotated video

## How it works

1. **Capture** (`capture.py`): reads frames from a webcam or a file.
2. **Detect** (`detect.py`): YOLO returns a box and a class for each object.
3. **Track** (`tracker.py`): matches new boxes to known objects by IoU (how much two boxes overlap), best pair first. An object that disappears keeps its ID for up to `max_missed` frames (default 10, `detect` uses 60).

## Findings

### Camera

- **Light sets the frame rate.** The webcam gives 640×480 at 30 FPS in good light and about 10 FPS in a dark room, because auto-exposure lengthens each exposure.
- **Slow processing means old frames.** On a file, it looks like slow motion. On a live camera, the driver buffer returns stale frames, so the picture lags. Real-time systems should process the latest frame, not every frame.
- **Channel order fails silently.** OpenCV gives BGR, but models usually train on RGB. A mismatch raises no error, only worse accuracy.

### Detection

Inference time per frame on a GTX 1050 Ti and an i5-8300H:

| Model | GPU | CPU |
|---|---|---|
| `yolo11n` | 16 ms | 65 ms |
| `yolo11s` | ~21 ms | ~110–140 ms |

- **The bottleneck moves.** With `yolo11n` in a dim room, the GPU loop ran at 17 FPS because it was waiting for the camera. On the CPU it ran at 14.6 FPS because of the model.
- **The first frame is slow.** `yolo11s` took 694 ms on its first GPU frame, against ~21 ms afterwards. Warm the model up before relying on it.
- **The confidence threshold is a trade-off.** A low value misses fewer objects but adds false ones; a high value does the opposite. The right choice depends on which mistake costs more.
- **Confidence is not correctness.** In the dark, a phone flashlight was detected as "traffic light" at 0.83. No reasonable threshold removes that error.
- **Detections flicker** when an object is partly hidden, which is why tracking is needed.

### Tracking

Tested on a 324-frame dashcam clip, resized to 1280×676:

- **Steady driving works.** The closest car kept its ID for the first 261 frames.
- **`max_missed` decides how long an object can hide.** With 10 frames (a third of a second at 30 FPS), hiding behind a desk changed the ID. With 60 (2 seconds), it survived. The cost: someone else appearing in the same place can inherit the ID.
- **Camera bumps break IDs.** IoU matching assumes boxes barely move between frames, but a bump shifts the whole image.
- **Small objects lose their IDs first.** The same bump cost the distant car its ID, but not the closer one:

| Bump | Car | Shift | IoU (threshold 0.3) | ID |
|---|---|---|---|---|
| Frame 22 → 23 | near | 11 px | 0.49 | kept |
| Frame 22 → 23 | far | 13 px | 0.22 | lost |
| Frame 261 → 262 | near | 41 px | 0.18 | lost |
| Frame 261 → 262 | far | 43 px | 0.00 | lost |

- **Camera motion compensation fixes the bumps.** ByteTrack, which predicts motion, lost the same cars as my tracker. BoT-SORT, which also corrects for camera movement, kept both through every bump, but took 31.6 ms per frame instead of 16.7 ms.

## Known limits

- The tracker doesn't predict motion or compensate for camera movement.
- Labels can overlap, or run off the top of the frame.
- A saved webcam video uses the frame rate the camera reports, so it plays too fast if the camera slowed down in low light. `time_s` in the log has the real timing.
