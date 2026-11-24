import numpy as np

from sklearn.metrics import confusion_matrix

CUES = [
    "clear_ahead",
    "veer_left",
    "veer_right",
    "stop",
    "uncertain",
]

MOVEMENT_CUES = {
    "clear_ahead",
    "veer_left",
    "veer_right",
}

# evaluate navigation guidance against labeled cues
def compute_guidance_metrics(
    predicted_cues,
    ground_truth_cues,
    safe_cues=None
):
    predicted = np.asarray(predicted_cues)
    ground_truth = np.asarray(ground_truth_cues)

    if predicted.ndim != 1 or ground_truth.ndim != 1:
        raise ValueError("Cues must be one-dimensional")

    if predicted.shape != ground_truth.shape:
        raise ValueError("Cue arrays must have the same shape")

    if predicted.size == 0:
        raise ValueError("Cue arrays cannot be empty")

    if not np.isin(predicted, CUES).all():
        raise ValueError("Invalid predicted cue")

    if not np.isin(ground_truth, CUES).all():
        raise ValueError("Invalid ground-truth cue")

    correct = predicted == ground_truth
    accuracy = float(np.mean(correct))

    warning_required = np.isin(
        ground_truth,
        ["veer_left", "veer_right", "stop"]
    )

    # app says clear even though a warning is required
    missed_warnings = (
        warning_required
        & (predicted == "clear_ahead")
    )

    # app gives a warning when the reference says clear
    unnecessary_warnings = (
        (ground_truth == "clear_ahead")
        & np.isin(
            predicted,
            ["veer_left", "veer_right", "stop"]
        )
    )

    wrong_direction = (
        ((ground_truth == "veer_left")
         & (predicted == "veer_right"))
        |
        ((ground_truth == "veer_right")
         & (predicted == "veer_left"))
    )

    unsafe_count = None
    unsafe_rate = None

    # a frame can have multiple safe movement directions
    # ground-truth annotators should specify those directions
    if safe_cues is not None:

        if len(safe_cues) != len(predicted):
            raise ValueError("Safe-cue labels must align")

        unsafe_count = 0
        n_safety_labeled = 0

        for cue, allowed in zip(predicted, safe_cues):

            if allowed is None:
                continue

            n_safety_labeled += 1

            if (
                cue in MOVEMENT_CUES
                and cue not in allowed
            ):
                unsafe_count += 1

        unsafe_rate = (
            unsafe_count / n_safety_labeled
            if n_safety_labeled
            else None
        )

    matrix = confusion_matrix(
        ground_truth,
        predicted,
        labels=CUES
    )

    n_required = int(warning_required.sum())

    return {
        "accuracy": accuracy,
        "correct": int(correct.sum()),
        "total": int(predicted.size),
        "missed_warnings": int(missed_warnings.sum()),
        "missed_warning_rate": (
            int(missed_warnings.sum()) / n_required
            if n_required else None
        ),
        "unnecessary_warnings": int(
            unnecessary_warnings.sum()
        ),
        "wrong_direction": int(wrong_direction.sum()),
        "unsafe_guidance_count": unsafe_count,
        "unsafe_guidance_rate": unsafe_rate,
        "confusion_matrix": matrix.tolist(),
        "labels": CUES,
    }