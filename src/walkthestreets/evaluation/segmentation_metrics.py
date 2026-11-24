import numpy as np

# evaluate a predicted binary walkable-region mask
def compute_segmentation_metrics(predicted_mask, ground_truth_mask):
    predicted = np.asarray(predicted_mask)
    ground_truth = np.asarray(ground_truth_mask)

    # make sure both masks have the same dimensions
    if predicted.shape != ground_truth.shape:
        raise ValueError("Masks must have the same shape")

    if predicted.size == 0:
        raise ValueError("Masks cannot be empty")

    # expect binary masks, where 1 is walkable
    # and 0 is non-walkable
    if not np.isin(predicted, [0, 1]).all():
        raise ValueError("Predicted mask must be binary")

    if not np.isin(ground_truth, [0, 1]).all():
        raise ValueError("Ground-truth mask must be binary")

    predicted = predicted.astype(bool)
    ground_truth = ground_truth.astype(bool)

    # calculate pixel level confusion matrix values
    tp = int(np.sum(predicted & ground_truth))
    tn = int(np.sum(~predicted & ~ground_truth))
    fp = int(np.sum(predicted & ~ground_truth))
    fn = int(np.sum(~predicted & ground_truth))

    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    # dice coefficient
    dice = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else 1.0
    )

    return {
        "iou": iou,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "dice": dice,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }