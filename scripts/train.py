#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 GDRGX5
"""Reproduce the documented YOLOv8n fine-tuning configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n on a locally downloaded D-Fire dataset."
    )
    parser.add_argument("--data", required=True, type=Path, help="Path to dataset YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model or checkpoint")
    parser.add_argument("--epochs", default=300, type=int)
    parser.add_argument("--patience", default=50, type=int)
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--device", default="0", help="Ultralytics device value, e.g. 0 or cpu")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--project", default="runs", type=Path)
    parser.add_argument("--name", default="fire_smoke_v8n")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        pretrained=True,
        seed=0,
        deterministic=True,
        amp=True,
    )


if __name__ == "__main__":
    main()
