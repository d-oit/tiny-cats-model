"""tests/test_upload_to_huggingface.py

Guards manual Hub publication: a requested quantized model must either be
uploaded or fail the run. The old workflow passed paths that did not exist and
the script silently omitted them, publishing releases without the quantized
model the operator selected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

pytest.importorskip("huggingface_hub", reason="upload_to_huggingface requires it")

REVISION = "0123456789abcdef0123456789abcdef01234567"


class _FakeApi:
    def __init__(self, uploaded: list[Path]) -> None:
        self.uploaded = uploaded

    def upload_folder(self, folder_path: str, **_: object) -> object:
        root = Path(folder_path)
        self.uploaded.extend(
            sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
        )
        return type("Commit", (), {"oid": REVISION})()


def _prepare(monkeypatch: pytest.MonkeyPatch, uploaded: list[Path]) -> None:
    import upload_to_huggingface as module

    monkeypatch.setattr(module, "require_hf_token", lambda token=None: "fake-token")
    monkeypatch.setattr(module, "create_repo", lambda *a, **k: None)
    monkeypatch.setattr(module, "upload_with_retry", lambda func, **k: func())
    monkeypatch.setattr(module, "HfApi", lambda: _FakeApi(uploaded))


def test_missing_requested_quantized_model_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import upload_to_huggingface as module

    _prepare(monkeypatch, [])
    onnx_path = tmp_path / "cats_classifier.onnx"
    onnx_path.write_bytes(b"graph")

    with pytest.raises(FileNotFoundError, match="quantized classifier"):
        module.upload_to_huggingface(
            onnx_classifier_path=str(onnx_path),
            quantized_classifier_path=str(tmp_path / "cats_quantized.onnx"),
            repo_id="d4oit/tiny-cats-model",
        )


def test_quantized_models_are_uploaded_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import upload_to_huggingface as module

    uploaded: list[Path] = []
    _prepare(monkeypatch, uploaded)
    classifier = tmp_path / "cats_classifier.onnx"
    quantized_classifier = tmp_path / "cats_quantized.onnx"
    generator = tmp_path / "generator.onnx"
    quantized_generator = tmp_path / "generator_quantized.onnx"
    for path, payload in (
        (classifier, b"classifier"),
        (quantized_classifier, b"quantized-classifier"),
        (generator, b"generator"),
        (quantized_generator, b"quantized-generator"),
    ):
        path.write_bytes(payload)

    result = module.upload_to_huggingface(
        onnx_classifier_path=str(classifier),
        quantized_classifier_path=str(quantized_classifier),
        onnx_generator_path=str(generator),
        quantized_generator_path=str(quantized_generator),
        repo_id="d4oit/tiny-cats-model",
    )

    assert result["revision"] == REVISION
    assert Path("classifier/model_quantized.onnx") in uploaded
    assert Path("generator/model_quantized.onnx") in uploaded
    assert Path("classifier/model.onnx") in uploaded
    assert Path("generator/model.onnx") in uploaded
    assert "classifier/model_quantized.onnx" in result["files_uploaded"]
    assert "generator/model_quantized.onnx" in result["files_uploaded"]
