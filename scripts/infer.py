#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 GDRGX5
"""Run the sanitized YOLOv8 ONNX model with OpenCV DNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = ("smoke", "fire")
CLASS_COLORS = ((255, 170, 0), (0, 70, 255))  # BGR
INPUT_SIZE = 640


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    pad_x = (size - resized_width) // 2
    pad_y = (size - resized_height) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
    return canvas, scale, pad_x, pad_y


def decode(
    output: np.ndarray,
    image_shape: tuple[int, int],
    scale: float,
    pad_x: int,
    pad_y: int,
    confidence_threshold: float,
    iou_threshold: float,
) -> list[dict[str, object]]:
    rows = np.squeeze(output)
    expected_columns = 4 + len(CLASS_NAMES)
    if rows.ndim != 2:
        raise ValueError(f"Unexpected model output rank: {rows.shape}")
    if rows.shape[0] == expected_columns:
        rows = rows.T
    if rows.shape[1] != expected_columns:
        raise ValueError(f"Unexpected model output shape: {rows.shape}")

    image_height, image_width = image_shape
    candidates: list[dict[str, object]] = []
    for row in rows:
        scores = row[4:]
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])
        if confidence < confidence_threshold:
            continue

        coordinates = row[:4].astype(float)
        # Some Ultralytics ONNX exports return normalized xywh values (0–1),
        # while others return input-pixel coordinates. Support both layouts.
        if float(np.max(np.abs(coordinates))) <= 2.0:
            coordinates *= INPUT_SIZE
        center_x, center_y, width, height = (float(value) for value in coordinates)
        left = round((center_x - width / 2 - pad_x) / scale)
        top = round((center_y - height / 2 - pad_y) / scale)
        box_width = round(width / scale)
        box_height = round(height / scale)

        left = max(0, min(left, image_width - 1))
        top = max(0, min(top, image_height - 1))
        box_width = max(1, min(box_width, image_width - left))
        box_height = max(1, min(box_height, image_height - top))
        candidates.append(
            {
                "class_id": class_id,
                "label": CLASS_NAMES[class_id],
                "confidence": confidence,
                "box": [left, top, box_width, box_height],
            }
        )

    detections: list[dict[str, object]] = []
    # Apply NMS separately per class so overlapping smoke and fire can both remain.
    for class_id in range(len(CLASS_NAMES)):
        class_candidates = [item for item in candidates if item["class_id"] == class_id]
        if not class_candidates:
            continue
        indices = cv2.dnn.NMSBoxes(
            [item["box"] for item in class_candidates],
            [float(item["confidence"]) for item in class_candidates],
            confidence_threshold,
            iou_threshold,
        )
        for index in np.array(indices).reshape(-1):
            detections.append(class_candidates[int(index)])

    return sorted(detections, key=lambda item: float(item["confidence"]), reverse=True)


def draw(image: np.ndarray, detections: list[dict[str, object]]) -> np.ndarray:
    annotated = image.copy()
    for detection in detections:
        class_id = int(detection["class_id"])
        left, top, width, height = (int(value) for value in detection["box"])
        color = CLASS_COLORS[class_id]
        label = f'{detection["label"]} {float(detection["confidence"]):.2f}'
        cv2.rectangle(annotated, (left, top), (left + width, top + height), color, 2)
        cv2.putText(
            annotated,
            label,
            (left, max(20, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=repository_root / "models" / "fire_smoke_yolov8n.onnx",
    )
    parser.add_argument("--output", type=Path, help="Optional annotated image path")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1:
        raise ValueError("--confidence and --iou must be between 0 and 1")

    image_path = args.image.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    prepared, scale, pad_x, pad_y = letterbox(image, INPUT_SIZE)
    blob = cv2.dnn.blobFromImage(prepared, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True)
    network = cv2.dnn.readNetFromONNX(str(model_path))
    network.setInput(blob)
    output = network.forward()
    detections = decode(
        output,
        image.shape[:2],
        scale,
        pad_x,
        pad_y,
        args.confidence,
        args.iou,
    )

    print(json.dumps(detections, ensure_ascii=False, indent=2))
    if args.output:
        output_path = args.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), draw(image, detections)):
            raise OSError(f"Could not write output image: {output_path}")
        print(f"Saved annotated image: {output_path}")


if __name__ == "__main__":
    main()
