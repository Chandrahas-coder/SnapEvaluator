"""OpenCV paper detection, perspective correction and duplicate-image hashing."""
import hashlib
import os

import cv2
import numpy as np


def _order_points(points):
    rect = np.zeros((4, 2), dtype="float32")
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1)
    rect[0], rect[2] = points[np.argmin(total)], points[np.argmax(total)]
    rect[1], rect[3] = points[np.argmin(diff)], points[np.argmax(diff)]
    return rect


def detect_and_crop(raw, min_area_ratio=None):
    """Return (cropped JPEG bytes or None, reason). Crop the largest paper contour."""
    data = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return None, "invalid_image"
    h, w = image.shape[:2]
    ratio = float(min_area_ratio or os.getenv("PAPER_MIN_AREA_RATIO", "0.18"))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    paper = None
    for contour in contours[:15]:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.contourArea(approx) >= h * w * ratio:
            paper = approx.reshape(4, 2).astype("float32")
            break
    if paper is None:
        return None, "no_paper"
    rect = _order_points(paper)
    tl, tr, br, bl = rect
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 100 or height < 100:
        return None, "no_paper"
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, target)
    cropped = cv2.warpPerspective(image, matrix, (width, height))
    ok, encoded = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return (encoded.tobytes(), "paper_detected") if ok else (None, "invalid_image")


def image_hash(image_bytes):
    """Stable perceptual hash used to skip repeated camera frames."""
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return hashlib.sha256(image_bytes).hexdigest()
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))[:8, :8]
    bits = dct > np.median(dct[1:, 1:])
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"
