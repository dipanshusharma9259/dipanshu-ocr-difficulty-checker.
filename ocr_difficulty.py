"""Estimate how difficult an image will be for OCR, using image quality cues.

This is a transparent baseline classifier, not a trained model. Its score is
based on common OCR failure modes and should be calibrated against labeled
examples for a particular OCR engine or document domain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from ocr_learning import load_trained_model, predict_easy_probability


@dataclass(frozen=True)
class QualitySignal:
    key: str
    name: str
    score: float
    observed: str
    good_when: str
    improvement: str


WEIGHTS = {
    "resolution": 0.20,
    "sharpness": 0.25,
    "contrast": 0.20,
    "lighting": 0.12,
    "skew": 0.10,
    "text_evidence": 0.13,
}


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def _resolution_score(short_side: int) -> float:
    # More pixels generally preserve character strokes for OCR. The smaller
    # image dimension is a useful conservative proxy for page-sized inputs.
    if short_side < 320:
        return 20.0
    if short_side < 480:
        return 35.0
    if short_side < 700:
        return 52.0
    if short_side < 1000:
        return 68.0
    if short_side < 1500:
        return 84.0
    return 96.0


def _estimate_skew(gray: np.ndarray) -> float | None:
    """Estimate dominant near-horizontal line angle in degrees."""
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(25, width // 30),
        minLineLength=max(35, width // 5),
        maxLineGap=max(8, width // 40),
    )
    if lines is None:
        return None

    candidates: list[tuple[float, float]] = []
    # OpenCV builds may expose HoughLinesP output as either (N, 1, 4) or
    # (N, 4). Normalize both representations before reading line endpoints.
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in line)
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        if length >= width * 0.12 and abs(angle) <= 20:
            candidates.append((angle, length))

    if not candidates:
        return None
    # Weight longer lines more heavily; the median limits the effect of a
    # single border or other unrelated line in a photograph.
    candidates.sort(key=lambda item: item[0])
    total = sum(length for _, length in candidates)
    halfway = total / 2
    running = 0.0
    for angle, length in candidates:
        running += length
        if running >= halfway:
            return angle
    return candidates[-1][0]


def _text_evidence(gray: np.ndarray) -> tuple[int, float, bool, float]:
    """Return component count, foreground ratio, evidence flag, signal score."""
    softened = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        softened, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    foreground_ratio = float(np.count_nonzero(binary)) / binary.size
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    height, width = gray.shape
    plausible = 0
    for x, y, box_width, box_height, area in stats[1:count]:
        if (
            2 <= box_height <= max(12, int(height * 0.14))
            and 1 <= box_width <= max(20, int(width * 0.30))
            and 2 <= area <= max(30, int(height * width * 0.004))
        ):
            plausible += 1

    if plausible == 0 or foreground_ratio < 0.00025:
        signal_score = 8.0
    elif plausible < 4:
        signal_score = 42.0
    elif plausible < 10:
        signal_score = 62.0
    elif plausible < 25:
        signal_score = 80.0
    else:
        signal_score = 94.0

    # Very large foreground areas often mean a busy photo or a thresholding
    # failure rather than a clean text document.
    if foreground_ratio > 0.45:
        signal_score *= 0.45
    elif foreground_ratio > 0.30:
        signal_score *= 0.75

    has_evidence = plausible > 0 and foreground_ratio >= 0.00025
    return plausible, foreground_ratio, has_evidence, _clamp(signal_score)


def classify_image(image_bytes: bytes) -> dict[str, Any]:
    """Analyze encoded image bytes and return a binary OCR difficulty result.

    Args:
        image_bytes: JPEG, PNG, TIFF, WebP, BMP, or another OpenCV-readable file.

    Returns:
        A dictionary containing the class, 0–100 ease score, image dimensions,
        measured signals, and suggested preprocessing actions.
    """
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This file could not be read as an image.")

    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("The image is too small to analyze.")

    # Standardize analysis size so blur and connected-component measures do
    # not become prohibitively expensive for very large scans.
    scale = min(1.0, 1400.0 / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    work_height, work_width = gray.shape

    percentiles = np.percentile(gray, [5, 95])
    contrast_range = float(percentiles[1] - percentiles[0])
    contrast_score = _clamp((contrast_range - 20.0) / 1.25)

    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = _clamp(
        (np.log10(laplacian_variance + 1.0) - 0.85) / 1.55 * 100.0
    )

    # Smooth away glyphs, then compare tile medians to detect shadows and
    # uneven illumination without being too sensitive to individual letters.
    sigma = max(8.0, min(work_height, work_width) / 12.0)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    tile_medians = []
    for row in np.array_split(background, 4, axis=0):
        for tile in np.array_split(row, 4, axis=1):
            if tile.size:
                tile_medians.append(float(np.median(tile)))
    illumination_spread = float(np.std(tile_medians)) if tile_medians else 0.0
    lighting_score = _clamp(100.0 - illumination_spread * 1.7)

    skew_degrees = _estimate_skew(gray)
    skew_score = 82.0 if skew_degrees is None else _clamp(100.0 - abs(skew_degrees) * 8.0)

    component_count, foreground_ratio, has_text_evidence, text_score = _text_evidence(gray)
    resolution_score = _resolution_score(min(height, width))

    signal_scores = {
        "resolution": resolution_score,
        "sharpness": sharpness_score,
        "contrast": contrast_score,
        "lighting": lighting_score,
        "skew": skew_score,
        "text_evidence": text_score,
    }
    ease_score = round(sum(signal_scores[key] * WEIGHTS[key] for key in WEIGHTS))
    # A quality-only classifier should not claim the image is easy when no
    # plausible text was detected by the lightweight foreground analysis.
    if not has_text_evidence:
        ease_score = min(ease_score, 45)
    heuristic_ease_score = ease_score
    learned_model = load_trained_model()
    if learned_model is not None:
        ease_score = round(predict_easy_probability(signal_scores, learned_model) * 100)
        classification = "Easy" if ease_score >= 50 else "Difficult"
    else:
        classification = "Easy" if ease_score >= 60 else "Difficult"
    processing_tier = "Low" if classification == "Easy" else "High"
    estimated_ocr_passes = 1 if classification == "Easy" else 4

    signals = [
        QualitySignal(
            "resolution", "Resolution", resolution_score,
            f"{width} × {height} pixels", "more detail", "Use the original, highest-resolution image or rescan closer to the page.",
        ),
        QualitySignal(
            "sharpness", "Sharpness", sharpness_score,
            f"Laplacian variance {laplacian_variance:.1f}", "sharper text edges", "Refocus and recapture the image; avoid camera movement. A mild sharpening step may help.",
        ),
        QualitySignal(
            "contrast", "Text contrast", contrast_score,
            f"5th–95th percentile range {contrast_range:.0f}/255", "clear separation between text and background", "Increase contrast or try grayscale conversion followed by adaptive thresholding.",
        ),
        QualitySignal(
            "lighting", "Lighting uniformity", lighting_score,
            f"background variation {illumination_spread:.1f}/255", "even lighting", "Reduce shadows and glare; background normalization can help with uneven lighting.",
        ),
        QualitySignal(
            "skew", "Alignment", skew_score,
            "no strong line detected" if skew_degrees is None else f"estimated tilt {skew_degrees:+.1f}°",
            "level text lines", "Deskew the page before OCR, or correct perspective if the page was photographed at an angle.",
        ),
        QualitySignal(
            "text_evidence", "Text evidence", text_score,
            f"{component_count} text-like regions; {foreground_ratio:.1%} dark pixels",
            "visible, separated character-like shapes", "Crop to the text area and check that the image actually contains readable text.",
        ),
    ]

    recommendations = [
        {"signal": s.name, "action": s.improvement}
        for s in signals
        if s.score < 60
    ]
    if not has_text_evidence and not any(r["signal"] == "Text evidence" for r in recommendations):
        recommendations.insert(0, {
            "signal": "Text evidence",
            "action": "No clear text-like regions were found. Crop to the text area or check that the uploaded image contains readable text.",
        })

    return {
        "classification": classification,
        "ease_score": ease_score,
        "heuristic_ease_score": heuristic_ease_score,
        "processing_tier": processing_tier,
        "estimated_ocr_passes": estimated_ocr_passes,
        "learning_active": learned_model is not None,
        "learning_examples": int(learned_model["examples_count"]) if learned_model else 0,
        "learning_class_counts": learned_model["class_counts"] if learned_model else None,
        "feedback_features": signal_scores,
        "dimensions": {"width": width, "height": height},
        "has_text_evidence": has_text_evidence,
        "signals": [s.__dict__ for s in signals],
        "recommendations": recommendations,
        "classifier_note": (
            (
                f"Personalized logistic model trained from {learned_model['examples_count']} locally labeled images. "
                "Its score estimates OCR ease from image-quality measurements, not the confidence of an OCR engine. "
            )
            if learned_model
            else (
                "Heuristic estimate based on image quality; the personalized model activates after at least "
                "8 labeled images, with at least 4 in each class. This is not an OCR-engine confidence score. "
            )
        ) + "The low/high processing tier estimates OCR workload from recognition-pass count; it does not measure electricity use.",
    }
