#!/usr/bin/env python3
"""Resolve and verify what a manual Hub upload publishes.

The ``upload-hub.yml`` workflow asks for a model type (``all``,
``classifier`` or ``generator``). Every selected type must bring both its
PyTorch checkpoint and its ONNX graph, and each selected ONNX graph must
produce its quantized sibling before anything is published: a release that
silently drops a requested model is worse than a failed workflow.

Usage:
    python scripts/upload_hub_selection.py resolve --model-type all
    python scripts/upload_hub_selection.py verify --model-type classifier

``resolve`` writes ``classifier``/``generator`` (0 or 1) and the matching
``*_onnx``/``*_checkpoint``/``*_quantized`` paths to ``$GITHUB_OUTPUT`` and
exits non-zero when a selected input is missing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

MODEL_TYPES = ("all", "classifier", "generator")

# Selected type -> (checkpoint, ONNX graph, quantized ONNX output)
INPUTS: dict[str, tuple[str, str, str]] = {
    "classifier": ("best_cats_model.pt", "cats_classifier.onnx", "cats_quantized.onnx"),
    "generator": ("model.pt", "generator.onnx", "generator_quantized.onnx"),
}


def selected_types(model_type: str) -> list[str]:
    """Expand ``all`` and reject unknown selections."""
    if model_type == "all":
        return ["classifier", "generator"]
    if model_type not in INPUTS:
        raise ValueError(
            f"Unknown model type {model_type!r}; expected one of {MODEL_TYPES}"
        )
    return [model_type]


def artifacts_for(model_type: str) -> dict[str, str]:
    """Map each selected type to its checkpoint, ONNX and quantized paths."""
    artifacts: dict[str, str] = {}
    for kind in selected_types(model_type):
        checkpoint, onnx_path, quantized = INPUTS[kind]
        artifacts[f"{kind}_checkpoint"] = checkpoint
        artifacts[f"{kind}_onnx"] = onnx_path
        artifacts[f"{kind}_quantized"] = quantized
    return artifacts


def missing_inputs(model_type: str, root: Path = Path(".")) -> list[str]:
    """Selected inputs that are absent or empty on disk."""
    missing: list[str] = []
    for kind in selected_types(model_type):
        for name in INPUTS[kind][:2]:
            path = root / name
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(name)
    return missing


def missing_outputs(model_type: str, root: Path = Path(".")) -> list[str]:
    """Quantized outputs a selected type has not produced yet."""
    missing: list[str] = []
    for kind in selected_types(model_type):
        path = root / INPUTS[kind][2]
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(INPUTS[kind][2])
    return missing


def _write_outputs(values: dict[str, str]) -> None:
    line = "".join(f"{key}={value}\n" for key, value in values.items())
    destination = os.environ.get("GITHUB_OUTPUT")
    if destination:
        with open(destination, "a", encoding="utf-8") as handle:
            handle.write(line)
    else:
        print(line, end="")


def _resolve(model_type: str) -> int:
    missing = missing_inputs(model_type)
    if missing:
        print(f"::error::Missing selected model inputs: {missing}")
        return 1
    artifacts = artifacts_for(model_type)
    values = {
        "classifier": "1" if "classifier" in selected_types(model_type) else "0",
        "generator": "1" if "generator" in selected_types(model_type) else "0",
        **artifacts,
    }
    _write_outputs(values)
    print(f"Selected artifacts: {artifacts}")
    return 0


def _verify(model_type: str) -> int:
    missing = missing_outputs(model_type)
    if missing:
        print(f"::error::Missing quantized outputs: {missing}")
        return 1
    print(
        f"Quantized outputs present: {[INPUTS[kind][2] for kind in selected_types(model_type)]}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("resolve", "verify"))
    parser.add_argument("--model-type", choices=MODEL_TYPES, required=True)
    args = parser.parse_args(argv)
    try:
        return (
            _resolve(args.model_type)
            if args.action == "resolve"
            else _verify(args.model_type)
        )
    except ValueError as error:
        print(f"::error::{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
