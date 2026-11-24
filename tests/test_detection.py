import pytest

from walkthestreets.evaluation.detection_metrics import (
    bbox_iou,
    compute_detection_metrics,
    compute_map,
)

def make_prediction(
    label="pole",
    box=None,
    confidence=0.9
):
    return {
        "class": label,
        "bbox": box if box is not None else [0, 0, 10, 10],
        "confidence": confidence,
    }


def make_ground_truth(label="pole", box=None):
    return {
        "class": label,
        "bbox": box if box is not None else [0, 0, 10, 10],
    }


def test_identical_boxes():
    assert bbox_iou(
        [0, 0, 10, 10],
        [0, 0, 10, 10]
    ) == 1.0


def test_nonoverlapping_boxes():
    assert bbox_iou(
        [0, 0, 10, 10],
        [20, 20, 30, 30]
    ) == 0.0


def test_partial_overlap():
    assert bbox_iou(
        [0, 0, 10, 10],
        [5, 0, 15, 10]
    ) == pytest.approx(1 / 3)


def test_perfect_detection():
    metrics = compute_detection_metrics(
        [make_prediction()],
        [make_ground_truth()]
    )

    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0


def test_missed_obstacle():
    metrics = compute_detection_metrics(
        [],
        [make_ground_truth()]
    )

    assert metrics["fn"] == 1
    assert metrics["recall"] == 0.0


def test_false_alarm():
    metrics = compute_detection_metrics(
        [make_prediction()],
        []
    )

    assert metrics["fp"] == 1
    assert metrics["precision"] == 0.0


def test_wrong_class():
    metrics = compute_detection_metrics(
        [make_prediction(label="chair")],
        [make_ground_truth(label="pole")]
    )

    assert metrics["tp"] == 0
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1


def test_duplicate_detections():
    predictions = [
        make_prediction(confidence=0.95),
        make_prediction(confidence=0.85),
    ]

    metrics = compute_detection_metrics(
        predictions,
        [make_ground_truth()]
    )

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0


def test_insufficient_overlap():
    metrics = compute_detection_metrics(
        [make_prediction(box=[5, 0, 15, 10])],
        [make_ground_truth()]
    )

    assert metrics["tp"] == 0
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1


def test_low_confidence_prediction():
    metrics = compute_detection_metrics(
        [make_prediction(confidence=0.1)],
        [make_ground_truth()]
    )

    assert metrics["tp"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 1


def test_empty_frame():
    metrics = compute_detection_metrics([], [])

    assert metrics["tp"] == 0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0


def test_perfect_map():
    frames = [{
        "predictions": [make_prediction()],
        "ground_truth": [make_ground_truth()],
    }]

    assert compute_map(frames)["map"] == 1.0


def test_completely_missed_map():
    frames = [{
        "predictions": [],
        "ground_truth": [make_ground_truth()],
    }]

    assert compute_map(frames)["map"] == 0.0


def test_partial_recall_map():
    frames = [
        {
            "predictions": [make_prediction()],
            "ground_truth": [make_ground_truth()],
        },
        {
            "predictions": [],
            "ground_truth": [make_ground_truth()],
        },
    ]

    assert compute_map(frames)["map"] == pytest.approx(0.5)