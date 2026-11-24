import numpy as np
import pytest

from walkthestreets.evaluation.depth_metrics import (
    compute_depth_metrics,
)

def test_perfect_depth():
    ground_truth = np.array([1.0, 2.0, 3.0])
    predicted = ground_truth.copy()

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["abs_rel"] == 0.0
    assert metrics["bias"] == 0.0
    assert metrics["within_tolerance"] == 1.0
    assert metrics["valid_coverage"] == 1.0


def test_overestimated_depth():
    ground_truth = np.array([1.0, 2.0, 3.0])
    predicted = np.array([2.0, 3.0, 4.0])

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["mae"] == 1.0
    assert metrics["rmse"] == 1.0
    assert metrics["bias"] == 1.0


def test_underestimated_depth():
    ground_truth = np.array([2.0, 3.0, 4.0])
    predicted = np.array([1.0, 2.0, 3.0])

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["mae"] == 1.0
    assert metrics["bias"] == -1.0


def test_relative_error():
    ground_truth = np.array([2.0, 4.0])
    predicted = np.array([3.0, 5.0])

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["abs_rel"] == pytest.approx(0.375)


def test_invalid_ground_truth():
    ground_truth = np.array([2.0, 0.0, np.nan])
    predicted = np.array([2.5, 1.0, 3.0])

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["n_valid"] == 1
    assert metrics["mae"] == 0.5


def test_invalid_predictions():
    ground_truth = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.0, np.nan, -1.0])

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["n_valid"] == 1
    assert metrics["valid_coverage"] == pytest.approx(1 / 3)


def test_no_valid_predictions():
    ground_truth = np.array([1.0, 2.0])
    predicted = np.array([0.0, np.nan])

    metrics = compute_depth_metrics(
        predicted, ground_truth
    )

    assert metrics["valid_coverage"] == 0.0
    assert metrics["mae"] is None


def test_no_valid_ground_truth():
    with pytest.raises(ValueError):
        compute_depth_metrics([1.0, 2.0], [0.0, 0.0])


def test_mismatched_shapes():
    with pytest.raises(ValueError):
        compute_depth_metrics([1.0], [1.0, 2.0])


def test_distance_tolerance():
    metrics = compute_depth_metrics(
        [1.25, 2.75],
        [1.0, 2.0],
        tolerance=0.5
    )

    assert metrics["within_tolerance"] == 0.5