"""Estimate how the picture moved between two frames because the drone moved."""

import cv2
import numpy as np

STILL = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class CameraMotion:
    def __init__(self, width=480):
        self.width = width
        self._previous = None

    def update(self, frame, ignore_boxes=()):
        """Return a 2x3 matrix from the last frame to this one, in full-size pixels."""
        ratio = self.width / frame.shape[1]
        small = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, self._previous = self._previous, gray
        if previous is None:
            return STILL.copy()
        mask = np.full(gray.shape, 255, np.uint8)
        for box in ignore_boxes:                     # people move on their own
            x1, y1, x2, y2 = (int(max(0, v * ratio)) for v in box)
            mask[y1:y2, x1:x2] = 0
        points = cv2.goodFeaturesToTrack(previous, 200, 0.01, 8, mask=mask)
        if points is None or len(points) < 10:
            return STILL.copy()
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
        good = ok.ravel() == 1
        if good.sum() < 10:
            return STILL.copy()
        matrix, inliers = cv2.estimateAffinePartial2D(
            points[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        # Ripples give scattered motion. Only trust an answer most points agree on.
        if matrix is None or inliers.mean() < 0.5:
            return STILL.copy()
        matrix[:, 2] /= ratio
        return matrix
