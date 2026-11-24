import numpy as np
import pytest

from walkthestreets.evaluation.segmentation_metrics import (
    compute_segmentation_metrics,
)

# prediction exactly matches the ground truth
def test_perfect_segmentation():
    ground_truth = np.array([
        [1, 1],
        [0, 0]
    ])

    predicted = ground_truth.copy()
    metrics = compute_segmentation_metrics(
        predicted, ground_truth
    )

    assert metrics["iou"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["dice"] == 1.0

# prediction is completely incorrect
def test_no_overlap():
    predicted = np.array([
        [1, 1],
        [0, 0]
    ])

    ground_truth = np.array([
        [0, 0],
        [1, 1]
    ])

    metrics = compute_segmentation_metrics(
        predicted, ground_truth
    )

    assert metrics["iou"] == 0.0
    assert metrics["accuracy"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0

# prediction is partially correct
def test_partial_overlap():
    predicted = np.array([
        [1, 1],
        [0, 0]
    ])

    ground_truth = np.array([
        [1, 0],
        [1, 0]
    ])

    metrics = compute_segmentation_metrics(
        predicted, ground_truth
    )

    assert metrics["tp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1

    assert metrics["iou"] == pytest.approx(1 / 3)
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["dice"] == 0.5

# neither mask contains a walkable region
def test_no_walkable_region():
    predicted = np.zeros((3, 3))
    ground_truth = np.zeros((3, 3))

    metrics = compute_segmentation_metrics(
        predicted, ground_truth
    )

    assert metrics["iou"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0

# prediction incorrectly labels an unsafe area as walkable
def test_false_walkable_region():
    predicted = np.ones((3, 3))
    ground_truth = np.zeros((3, 3))

    metrics = compute_segmentation_metrics(
        predicted, ground_truth
    )

    assert metrics["fp"] == 9
    assert metrics["iou"] == 0.0
    assert metrics["precision"] == 0.0

# masks with different dimensions should be rejected
def test_mismatched_dimensions():
    predicted = np.zeros((2, 2))
    ground_truth = np.zeros((3, 3))

    with pytest.raises(ValueError):
        compute_segmentation_metrics(
            predicted, ground_truth
        )

# non-binary segmentation masks should be rejected
def test_invalid_mask():
    predicted = np.array([[0, 2]])
    ground_truth = np.array([[0, 1]])

    with pytest.raises(ValueError):
        compute_segmentation_metrics(
            predicted, ground_truth
        )