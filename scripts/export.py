#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 GDRGX5
"""Export a trusted local Ultralytics checkpoint to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted local best.pt checkpoint")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=19)
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve()
    if checkpoint.suffix.lower() != ".pt" or not checkpoint.is_file():
        raise FileNotFoundError(f"Expected an existing .pt checkpoint: {checkpoint}")

    # PyTorch checkpoints use pickle internally. Load only a checkpoint you trust.
    model = YOLO(str(checkpoint))
    exported = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset)
    print(f"Exported: {exported}")
    print("Review and sanitize ONNX metadata before publishing the file.")


if __name__ == "__main__":
    main()
