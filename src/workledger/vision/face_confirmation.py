"""Three independent detector observations, never three JPEG polls or flow predictions."""

import numpy as np


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return intersection / max(
        1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    )


class FaceConfirmation:
    def __init__(self, min_hits=3, max_gap=5.0):
        self.min_hits, self.max_gap = min_hits, max_gap
        self.previous = []
        self.last_at = None

    def update(self, boxes, at):
        if at is not None and self.last_at is not None and at <= self.last_at:
            return [False] * len(boxes)
        previous = (
            self.previous
            if self.last_at is None or at is None or at - self.last_at <= self.max_gap
            else []
        )
        used = set()
        current, confirmed = [], []
        for box in boxes:
            ranked = sorted(
                [
                    (iou(box, old), i, hits)
                    for i, (old, hits) in enumerate(previous)
                    if i not in used
                ],
                reverse=True,
            )
            hits = 1
            if (
                ranked
                and ranked[0][0] >= 0.25
                and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.1)
            ):
                _, index, count = ranked[0]
                used.add(index)
                hits = count + 1
            current.append((np.asarray(box).copy(), hits))
            confirmed.append(hits >= self.min_hits)
        self.previous, self.last_at = current, at
        return confirmed
