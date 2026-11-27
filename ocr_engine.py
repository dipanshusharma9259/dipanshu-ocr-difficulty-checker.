"""Run Tesseract OCR, with optional image enhancement for difficult inputs."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


def _recognize(gray: np.ndarray, language: str) -> dict[str, Any]:
    data = pytesseract.image_to_data(
        gray,
        lang=language,
        config="--oem 3 --psm 6",
        output_type=Output.DICT,
    )

    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []
    for index, raw_word in enumerate(data["text"]):
        word = raw_word.strip()
        if not word:
            continue
        try:
            confidence = float(data["conf"][index])
        except (ValueError, TypeError):
            continue
        if confidence < 0:
            continue

        key = (
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        lines.setdefault(key, []).append(word)
        confidences.append(confidence)

    text = "\n".join(" ".join(words) for words in lines.values()).strip()
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    return {"text": text, "confidence": mean_confidence}


def _enhanced_variants(gray: np.ndarray) -> list[tuple[str, np.ndarray]]:
    height, width = gray.shape
    scale = min(2.0, 1200.0 / max(1, min(height, width)), 2400.0 / max(height, width))
    if abs(scale - 1.0) > 0.01:
        gray = cv2.resize(
            gray,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)
    min_dimension = min(contrast.shape)
    block_size = min(31, min_dimension if min_dimension % 2 else min_dimension - 1)
    block_size = max(3, block_size)
    binary = cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        11,
    )
    _, otsu = cv2.threshold(
        contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return [
        ("upscaled and contrast-enhanced", contrast),
        ("adaptive threshold", binary),
        ("Otsu threshold", otsu),
    ]


def perform_ocr(
    image_bytes: bytes,
    classification: str = "Easy",
    language: str = "eng",
) -> dict[str, Any]:
    """Extract text from an uploaded image using Tesseract.

    Easy images use one recognition pass on the original. Difficult images
    also try three preprocessing variants (four passes total), returning the
    result with the highest average word confidence. Pass count is a workload
    estimate, not a direct measurement of electricity use.
    """
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This file could not be read as an image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    candidates: list[tuple[str, np.ndarray]] = [("original image", gray)]
    if classification.lower() == "difficult":
        candidates.extend(_enhanced_variants(gray))

    results = []
    for method, candidate in candidates:
        recognized = _recognize(candidate, language)
        results.append({**recognized, "method": method})

    # Keep original on ties, especially when all variants return no text.
    best = max(results, key=lambda item: item["confidence"])
    return {
        "text": best["text"],
        "confidence": round(best["confidence"], 1),
        "method": best["method"],
        "language": language,
        "processing_tier": "High" if classification.lower() == "difficult" else "Low",
        "attempted_passes": len(results),
    }
