"""Vectorized employee matching with explicit pose thresholds and margins."""

import numpy as np


class PoseAdaptiveMatcher:
    def __init__(
        self,
        ids,
        matrix,
        frontal_threshold=0.45,
        frontal_margin=0.08,
        side_threshold=0.36,
        side_margin=0.06,
        masked_threshold=0.33,
    ):
        self.ids = np.asarray(ids, dtype=str)
        self.employee_ids = frozenset(self.ids.tolist())
        self.matrix = np.asarray(matrix, dtype=np.float32).reshape(-1, 512)
        if len(self.ids) != len(self.matrix) or not np.isfinite(self.matrix).all():
            raise ValueError("Invalid employee gallery")
        if len(self.matrix):
            norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
            if np.any(norms < 1e-8):
                raise ValueError("Gallery contains an empty embedding")
            self.matrix = self.matrix / norms
        self.matrix = np.ascontiguousarray(self.matrix, dtype=np.float32)
        self.ids.setflags(write=False)
        self.matrix.setflags(write=False)
        self.unique_ids, self.group_index = np.unique(self.ids, return_inverse=True)
        self.masked_threshold = masked_threshold
        self.frontal_threshold, self.frontal_margin = frontal_threshold, frontal_margin
        self.side_threshold, self.side_margin = side_threshold, side_margin

    def match(self, embedding, yaw_ratio, masked=False, on_diagnostic=None):
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if vector.shape != (512,) or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Expected a finite 512-D embedding")
        if not len(self.ids):
            return None, 0.0, 0.0
        similarities = self.matrix @ (vector / norm)
        grouped = np.full(len(self.unique_ids), -np.inf, dtype=np.float32)
        np.maximum.at(grouped, self.group_index, similarities)
        scores = sorted(zip(grouped.tolist(), self.unique_ids.tolist()), reverse=True)
        best, employee = scores[0]
        gap = best - (scores[1][0] if len(scores) > 1 else 0.0)
        threshold, margin = (
            (self.frontal_threshold, self.frontal_margin)
            if yaw_ratio >= 0.5
            else (self.side_threshold, self.side_margin)
        )
        if masked:
            threshold, margin = self.masked_threshold, 0.06
        decision = (str(employee) if best >= threshold and gap >= margin else None), best, gap
        if on_diagnostic is not None:
            from .diagnostics import match_diagnostic

            match_diagnostic(on_diagnostic, scores[:2], decision, threshold, margin)
        return decision
