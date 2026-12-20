"""tests/test_upload_hub_selection.py

Guards the manual Hub upload selection: a selected model type must bring its
checkpoint and ONNX graph, and every selected ONNX graph must produce its
quantized sibling before publication. The old workflow skipped all of this
silently (NameError masked by ``|| echo``), publishing releases without the
quantized model the operator asked for.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import upload_hub_selection as selection


def _touch(root: Path, *names: str) -> None:
    for name in names:
        (root / name).write_bytes(b"weights")


def test_all_selects_both_types() -> None:
    assert selection.selected_types("all") == ["classifier", "generator"]
    assert selection.selected_types("classifier") == ["classifier"]
    assert selection.selected_types("generator") == ["generator"]


def test_unknown_model_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model type"):
        selection.selected_types("both")


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        (
            "classifier",
            {"classifier_onnx", "classifier_checkpoint", "classifier_quantized"},
        ),
        (
            "generator",
            {"generator_onnx", "generator_checkpoint", "generator_quantized"},
        ),
        (
            "all",
            {
                "classifier_onnx",
                "classifier_checkpoint",
                "classifier_quantized",
                "generator_onnx",
                "generator_checkpoint",
                "generator_quantized",
            },
        ),
    ],
)
def test_artifacts_follow_the_selection(model_type: str, expected: set[str]) -> None:
    assert set(selection.artifacts_for(model_type)) == expected


def test_missing_selected_inputs_are_reported(tmp_path: Path) -> None:
    _touch(tmp_path, "best_cats_model.pt", "cats_classifier.onnx")

    assert selection.missing_inputs("classifier", tmp_path) == []
    assert selection.missing_inputs("all", tmp_path) == ["model.pt", "generator.onnx"]
    assert selection.missing_inputs("generator", tmp_path) == [
        "model.pt",
        "generator.onnx",
    ]


def test_empty_input_counts_as_missing(tmp_path: Path) -> None:
    (tmp_path / "best_cats_model.pt").write_bytes(b"")
    (tmp_path / "cats_classifier.onnx").write_bytes(b"graph")

    assert selection.missing_inputs("classifier", tmp_path) == ["best_cats_model.pt"]


def test_missing_quantized_output_blocks_selection(tmp_path: Path) -> None:
    _touch(tmp_path, "cats_quantized.onnx")

    assert selection.missing_outputs("classifier", tmp_path) == []
    assert selection.missing_outputs("all", tmp_path) == ["generator_quantized.onnx"]


def test_resolve_fails_on_missing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path, "best_cats_model.pt", "cats_classifier.onnx")

    assert selection.main(["resolve", "--model-type", "generator"]) == 1
    assert "Missing selected model inputs" in capsys.readouterr().out


def test_resolve_writes_selected_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    _touch(
        tmp_path,
        "best_cats_model.pt",
        "cats_classifier.onnx",
        "model.pt",
        "generator.onnx",
    )

    assert selection.main(["resolve", "--model-type", "all"]) == 0
    written = output.read_text()
    assert "classifier=1" in written
    assert "generator=1" in written
    assert "classifier_quantized=cats_quantized.onnx" in written
    assert "generator_onnx=generator.onnx" in written


def test_verify_requires_quantized_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path, "cats_quantized.onnx")

    assert selection.main(["verify", "--model-type", "classifier"]) == 0
    assert selection.main(["verify", "--model-type", "all"]) == 1
    assert "Missing quantized outputs" in capsys.readouterr().out
