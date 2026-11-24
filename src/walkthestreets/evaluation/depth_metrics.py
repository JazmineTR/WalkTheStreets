import numpy as np

# evaluate predicted metric depth against ground truth
def compute_depth_metrics(
    predicted_depth,
    ground_truth_depth,
    tolerance=0.5
):
    predicted = np.asarray(predicted_depth, dtype=float)
    ground_truth = np.asarray(ground_truth_depth, dtype=float)

    if predicted.shape != ground_truth.shape:
        raise ValueError("Depth arrays must have the same shape")

    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative")

    # ground truth must be finite and positive
    valid_gt = (
        np.isfinite(ground_truth)
        & (ground_truth > 0)
    )

    # predictions also must be finite and positive
    valid_pred = (
        np.isfinite(predicted)
        & (predicted > 0)
    )

    valid = valid_gt & valid_pred

    n_ground_truth = int(valid_gt.sum())
    n_valid = int(valid.sum())

    if n_ground_truth == 0:
        raise ValueError("No valid ground-truth depth values")

    if n_valid == 0:
        return {
            "mae": None,
            "rmse": None,
            "abs_rel": None,
            "bias": None,
            "within_tolerance": None,
            "valid_coverage": 0.0,
            "n_valid": 0,
            "n_ground_truth": n_ground_truth,
        }

    predicted = predicted[valid]
    ground_truth = ground_truth[valid]

    errors = predicted - ground_truth
    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    abs_rel = np.mean(absolute_errors / ground_truth)
    bias = np.mean(errors)

    within_tolerance = np.mean(
        absolute_errors <= tolerance
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "abs_rel": float(abs_rel),
        "bias": float(bias),
        "within_tolerance": float(within_tolerance),
        "valid_coverage": n_valid / n_ground_truth,
        "n_valid": n_valid,
        "n_ground_truth": n_ground_truth,
    }