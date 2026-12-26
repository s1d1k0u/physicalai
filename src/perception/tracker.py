from dataclasses import dataclass


@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int]
    cls: int
    missed: int = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(
        self, detections: list[tuple[tuple[int, int, int, int], int]]
    ) -> list[Track]:
        # detections: [(box, cls), ...] for this frame
        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self.tracks):
            for detection_index, detection in enumerate(detections):
                if detection[1] != track.cls:
                    continue
                current_iou = iou(track.box, detection[0])
                pairs.append((current_iou, track_index, detection_index))
        pairs.sort(reverse=True)

        used_tracks = set()
        used_detections = set()

        for score, track_index, detection_index in pairs:
            if score < self.iou_threshold:
                break
            track = self.tracks[track_index]
            detection = detections[detection_index]

            if track.id in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track.id)
            used_detections.add(detection_index)
            track.box = detection[0]
            track.missed = 0

        for track in self.tracks:
            if track.id not in used_tracks:
                track.missed += 1

        self.tracks = [
            track for track in self.tracks if track.missed <= self.max_missed
        ]

        for detection_index, detection in enumerate(detections):
            if detection_index not in used_detections:
                self.tracks.append(
                    Track(id=self.next_id, box=detection[0], cls=detection[1])
                )
                self.next_id += 1

        return [track for track in self.tracks if track.missed == 0]


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    overlap_width = max(0, x2 - x1)
    overlap_height = max(0, y2 - y1)

    overlap_area = overlap_width * overlap_height
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    union_area = (a_area + b_area) - overlap_area

    if union_area == 0:
        return 0.0

    return overlap_area / union_area
