from __future__ import annotations

import cv2
import numpy as np


class OpenCVEmbeddingExtractor:
    """Deterministic baseline face descriptor using only OpenCV and NumPy."""

    model_name = "opencv_lbp_hog_v1"

    def embed(self, normalized_face: np.ndarray) -> np.ndarray:
        face = cv2.resize(normalized_face, (160, 160), interpolation=cv2.INTER_AREA)
        lbp = self._lbp_histogram(face)
        hog = self._hog_descriptor(face)
        projection = self._intensity_projection(face)
        vector = np.concatenate([lbp, hog, projection]).astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    @staticmethod
    def similarity(first: np.ndarray, second: np.ndarray) -> float:
        first_norm = np.linalg.norm(first)
        second_norm = np.linalg.norm(second)
        if first_norm == 0 or second_norm == 0:
            return 0.0
        return float(np.dot(first, second) / (first_norm * second_norm))

    @staticmethod
    def _lbp_histogram(face: np.ndarray) -> np.ndarray:
        center = face[1:-1, 1:-1]
        code = np.zeros_like(center, dtype=np.uint8)
        offsets = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
            (1, 0),
            (1, -1),
            (0, -1),
        ]
        for bit, (dy, dx) in enumerate(offsets):
            neighbor = face[1 + dy : 159 + dy, 1 + dx : 159 + dx]
            code |= ((neighbor >= center).astype(np.uint8) << bit)

        histograms = []
        for y in range(0, code.shape[0], 40):
            for x in range(0, code.shape[1], 40):
                cell = code[y : y + 40, x : x + 40]
                hist, _ = np.histogram(cell, bins=32, range=(0, 256), density=True)
                histograms.append(hist.astype(np.float32))
        return np.concatenate(histograms)

    @staticmethod
    def _hog_descriptor(face: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(face, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(face, cv2.CV_32F, 0, 1, ksize=3)
        magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        histograms = []
        for y in range(0, face.shape[0], 40):
            for x in range(0, face.shape[1], 40):
                cell_mag = magnitude[y : y + 40, x : x + 40].ravel()
                cell_angle = angle[y : y + 40, x : x + 40].ravel()
                hist, _ = np.histogram(cell_angle, bins=9, range=(0, 180), weights=cell_mag)
                histograms.append(hist.astype(np.float32))
        hog = np.concatenate(histograms)
        norm = np.linalg.norm(hog)
        return hog / norm if norm else hog

    @staticmethod
    def _intensity_projection(face: np.ndarray) -> np.ndarray:
        small = cv2.resize(face, (16, 16), interpolation=cv2.INTER_AREA)
        vector = small.astype(np.float32).ravel() / 255.0
        return vector
