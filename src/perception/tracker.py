from dataclasses import dataclass


@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int]
    cls: int
    missed: int = 0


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
