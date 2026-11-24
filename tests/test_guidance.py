import pytest

from walkthestreets.evaluation.guidance_metrics import (
    compute_guidance_metrics,
)

def test_perfect_guidance():
    cues = [
        "clear_ahead",
        "veer_left",
        "veer_right",
        "stop",
    ]

    metrics = compute_guidance_metrics(cues, cues)

    assert metrics["accuracy"] == 1.0
    assert metrics["missed_warnings"] == 0


def test_missed_warning():
    metrics = compute_guidance_metrics(
        ["clear_ahead"],
        ["stop"]
    )

    assert metrics["accuracy"] == 0.0
    assert metrics["missed_warnings"] == 1
    assert metrics["missed_warning_rate"] == 1.0


def test_unnecessary_warning():
    metrics = compute_guidance_metrics(
        ["stop"],
        ["clear_ahead"]
    )

    assert metrics["unnecessary_warnings"] == 1

def test_wrong_direction():
    metrics = compute_guidance_metrics(
        ["veer_left"],
        ["veer_right"]
    )

    assert metrics["wrong_direction"] == 1
    assert metrics["accuracy"] == 0.0

def test_unsafe_guidance():
    metrics = compute_guidance_metrics(
        ["clear_ahead"],
        ["stop"],
        safe_cues=[[]]
    )

    assert metrics["unsafe_guidance_count"] == 1
    assert metrics["unsafe_guidance_rate"] == 1.0

def test_multiple_valid_directions():
    metrics = compute_guidance_metrics(
        ["veer_right"],
        ["veer_left"],
        safe_cues=[["veer_left", "veer_right"]]
    )

    assert metrics["accuracy"] == 0.0
    assert metrics["unsafe_guidance_rate"] == 0.0

def test_confusion_matrix():
    metrics = compute_guidance_metrics(
        ["clear_ahead", "veer_left"],
        ["clear_ahead", "veer_right"]
    )

    assert len(metrics["confusion_matrix"]) == 5
    assert metrics["confusion_matrix"][0][0] == 1
    assert metrics["confusion_matrix"][2][1] == 1

def test_invalid_cue():
    with pytest.raises(ValueError):
        compute_guidance_metrics(
            ["invalid"], ["stop"]
        )

def test_empty_cues():
    with pytest.raises(ValueError):
        compute_guidance_metrics([], [])

def test_mismatched_lengths():
    with pytest.raises(ValueError):
        compute_guidance_metrics(
            ["clear_ahead"],
            ["clear_ahead", "veer_left"]
        )