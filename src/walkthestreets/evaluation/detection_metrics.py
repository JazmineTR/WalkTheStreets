import numpy as np

# calculate IoU between two xyxy bounding boxes
def bbox_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection_width = max(0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0

# match predictions to ground-truth objects in one frame
def match_detections(
    predictions,
    ground_truth,
    iou_threshold=0.5
):
    # match higher-confidence predictions first
    predictions = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = set()
    results = []

    for prediction in predictions:
        best_iou = -1.0
        best_index = None

        for index, actual in enumerate(ground_truth):

            # each actual object can only be matched once
            if index in matched:
                continue

            # object classes must agree
            if prediction["class"] != actual["class"]:
                continue

            iou = bbox_iou(
                prediction["bbox"],
                actual["bbox"]
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        is_tp = (
            best_index is not None
            and best_iou >= iou_threshold
        )

        if is_tp:
            matched.add(best_index)

        results.append({
            "class": prediction["class"],
            "confidence": prediction["confidence"],
            "tp": int(is_tp),
            "fp": int(not is_tp),
        })

    missed = [
        actual
        for index, actual in enumerate(ground_truth)
        if index not in matched
    ]

    return results, missed

# compute metrics from detection counts
def summarize_counts(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

# evaluate obstacle detections for one frame.
def compute_detection_metrics(
    predictions,
    ground_truth,
    iou_threshold=0.5,
    confidence_threshold=0.25
):
    predictions = [
        p for p in predictions
        if p["confidence"] >= confidence_threshold
    ]

    matches, missed = match_detections(
        predictions,
        ground_truth,
        iou_threshold
    )

    tp = sum(result["tp"] for result in matches)
    fp = sum(result["fp"] for result in matches)
    fn = len(missed)

    return summarize_counts(tp, fp, fn)

# calculate interpolated AP from dataset-wide matches
def compute_average_precision(matches, n_ground_truth):
    if n_ground_truth == 0:
        return None

    matches = sorted(
        matches,
        key=lambda item: item["confidence"],
        reverse=True
    )

    tp = np.cumsum([item["tp"] for item in matches])
    fp = np.cumsum([item["fp"] for item in matches])

    recall = tp / n_ground_truth

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp, dtype=float),
        where=(tp + fp) > 0
    )

    # construct the precision envelope
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(
        ([0.0], precision, [0.0])
    )

    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(
            precision[i],
            precision[i + 1]
        )

    indices = np.where(
        recall[1:] != recall[:-1]
    )[0]

    ap = np.sum(
        (recall[indices + 1] - recall[indices])
        * precision[indices + 1]
    )

    return float(ap)

# compute dataset-level mAP at a given IoU threshold
def compute_map(frames, iou_threshold=0.5):
    all_matches = []
    ground_truth_counts = {}

    for frame in frames:
        predictions = frame["predictions"]
        ground_truth = frame["ground_truth"]

        matches, _ = match_detections(
            predictions,
            ground_truth,
            iou_threshold
        )

        all_matches.extend(matches)

        for actual in ground_truth:
            label = actual["class"]

            ground_truth_counts[label] = (
                ground_truth_counts.get(label, 0) + 1
            )

    ap_by_class = {}

    for label, count in ground_truth_counts.items():

        class_matches = [
            result for result in all_matches
            if result["class"] == label
        ]

        ap_by_class[label] = compute_average_precision(
            class_matches, count
        )

    mean_ap = (
        float(np.mean(list(ap_by_class.values())))
        if ap_by_class
        else None
    )

    return {
        "map": mean_ap,
        "ap_by_class": ap_by_class,
        "iou_threshold": iou_threshold,
    }