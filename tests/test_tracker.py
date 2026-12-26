import pytest

from perception.tracker import IoUTracker, iou


def test_identical_boxes():
    box = (0, 0, 10, 10)
    assert iou(box, box) == 1.0


def test_half_overlap():
    a = (0, 0, 10, 10)
    b = (5, 0, 15, 10)
    assert iou(a, b) == pytest.approx(1 / 3)


def test_side_by_side_boxes():
    a = (0, 0, 10, 10)
    b = (20, 0, 30, 10)
    assert iou(a, b) == 0.0


def test_diagonal_boxes():
    a = (0, 0, 10, 10)
    b = (20, 20, 30, 30)
    assert iou(a, b) == 0.0


def test_id_survives_short_gap():
    person = ((0, 0, 10, 10), 0)
    tracker = IoUTracker(max_missed=2)

    tracker.update([person])
    tracker.update([])
    tracker.update([])
    tracks = tracker.update([person])

    assert [track.id for track in tracks] == [1]


def test_new_id_after_long_gap():
    person = ((0, 0, 10, 10), 0)
    tracker = IoUTracker(max_missed=2)

    tracker.update([person])
    tracker.update([])
    tracker.update([])
    tracker.update([])
    tracks = tracker.update([person])

    assert [track.id for track in tracks] == [2]
