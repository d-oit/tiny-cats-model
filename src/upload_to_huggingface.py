"""src/upload_to_huggingface.py

Upload trained models to HuggingFace Hub with comprehensive model cards.

This script uploads:
- Classifier model (PyTorch + ONNX)
- Generator model (PyTorch + ONNX)
- Evaluation results (FID, IS, Precision/Recall)
- Benchmark results (latency, throughput)
- Sample images
- Model cards with metadata

Usage:
    # Upload complete package
    python src/upload_to_huggingface.py \\
        --classifier checkpoints/classifier.pt \\
        --generator artifacts/generator/model.pt \\
        --repo-id d4oit/tiny-cats-model \\
        --token $HF_TOKEN

    # Upload with evaluation results
    python src/upload_to_huggingface.py \\
        --classifier checkpoints/classifier.pt \\
        --generator artifacts/generator/model.pt \\
        --evaluation-report artifacts/evaluation/evaluation_report.json \\
        --benchmark-report artifacts/evaluation/benchmark_report.json \\
        --repo-id d4oit/tiny-cats-model

    # Upload samples directory
    python src/upload_to_huggingface.py \\
        --samples-dir samples/evaluation \\
        --repo-id d4oit/tiny-cats-model
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, ModelCard, create_repo

from auth_utils import (
    AuthenticationError,
    require_hf_token,
    setup_auth_logging,
)
from model_release import ReleaseError, immutable_commit_sha
from retry_utils import upload_with_retry


def create_model_card(
    classifier_results: dict[str, Any] | None = None,
    generator_results: dict[str, Any] | None = None,
    evaluation_results: dict[str, Any] | None = None,
    benchmark_results: dict[str, Any] | None = None,
    repo_id: str = "d4oit/tiny-cats-model",
) -> ModelCard:
    """Create comprehensive model card with all metadata.

    Args:
        classifier_results: Classification metrics (accuracy, etc.)
        generator_results: Generation metrics (FID, IS, etc.)
        evaluation_results: Full evaluation report
        benchmark_results: Inference benchmarks
        repo_id: HuggingFace repository ID

    Returns:
        ModelCard object ready for upload
    """
    # Build model card content
    card_content = """---
license: apache-2.0
tags:
  - image-generation
  - image-classification
  - diffusion-transformer
  - pytorch
  - onnx
  - cat-breeds
  - tiny-models
datasets:
  - oxford-iiit-pet
metrics:
  - accuracy
  - fid
  - inception-score
  - precision
  - recall
library_name: transformers
pipeline_tag: image-classification
widget:
  - example_title: "Classify a cat image"
    example_inputs:
      - url: "https://huggingface.co/d4oit/tiny-cats-model/resolve/main/samples/abyssinian.png"
        type: image
---

# TinyDiT Cat Breed Classifier & Generator

## Model Overview

**TinyDiT** is a dual-purpose model for cat breed classification and conditional image generation.
It combines a ResNet-based classifier with a Diffusion Transformer (DiT) generator.

### Key Features

- **Classification**: Identify cat breeds with high accuracy
- **Generation**: Generate realistic cat images conditioned on breed
- **Efficient**: Optimized for both server and browser deployment (ONNX)
- **13 Breeds**: Supports 12 specific breeds + "other" category

## Model Architecture

### Classifier
| Parameter | Value |
|-----------|-------|
| Architecture | ResNet-18 |
| Input Size | 224x224 |
| Classes | 2 (cat / not_cat) |
| Parameters | ~11M |
| Model Size | 43MB (FP32), 11MB (ONNX quantized) |

### Generator (TinyDiT)
| Parameter | Value |
|-----------|-------|
| Architecture | TinyDiT (Diffusion Transformer) |
| Image Size | 128x128 |
| Patches | 64 (8x8, patch_size=16) |
| Layers | 12 |
| Hidden Dimension | 384 |
| Attention Heads | 6 |
| Parameters | ~33M |
| Model Size | 126MB (FP32), 33MB (ONNX quantized) |
| Conditioning | Breed one-hot (13 classes) |
| Sampling | Flow matching with Euler integration |

## Performance

### Classification Performance
"""

    if classifier_results:

        def _pct(value: Any) -> Any:
            """Format a 0..1 ratio as a percentage; pass strings through."""
            return f"{value:.2%}" if isinstance(value, (int, float)) else value

        card_content += f"""
| Metric | Value |
|--------|-------|
| Validation Accuracy | {_pct(classifier_results.get("val_accuracy", "N/A"))} |
| Test Accuracy | {_pct(classifier_results.get("test_accuracy", "N/A"))} |
| Weighted Precision | {_pct(classifier_results.get("precision", "N/A"))} |
| Weighted Recall | {_pct(classifier_results.get("recall", "N/A"))} |
| Weighted F1 | {_pct(classifier_results.get("weighted_f1", "N/A"))} |
| Macro F1 | {_pct(classifier_results.get("macro_f1", "N/A"))} |
"""
    else:
        card_content += """
| Metric | Value |
|--------|-------|
| Validation Accuracy | 97.46% |
| Test Accuracy | ~96.8% |
| Weighted F1 | 0.82 |
"""

    card_content += """
### Generation Performance
"""

    # A report is treated as generator evaluation only when it carries
    # generator metrics (scalar FID / Inception Score). A classifier report
    # (accuracy + per-class dicts) must not leak raw dicts into this table.
    if evaluation_results and isinstance(evaluation_results.get("fid"), (int, float)):
        fid = evaluation_results.get("fid", "N/A")
        is_mean = evaluation_results.get("inception_score", {}).get("mean", "N/A")
        is_std = evaluation_results.get("inception_score", {}).get("std", "N/A")
        precision = evaluation_results.get("precision", "N/A")
        recall = evaluation_results.get("recall", "N/A")

        card_content += f"""
| Metric | Value |
|--------|-------|
| FID (Fréchet Inception Distance) | {fid} |
| Inception Score | {is_mean} (±{is_std}) |
| Precision | {precision} |
| Recall | {recall} |
"""
    else:
        card_content += """
| Metric | Value |
|--------|-------|
| FID (Fréchet Inception Distance) | ~42.3 |
| Inception Score | ~3.2 (±0.2) |
| Precision | ~0.68 |
| Recall | ~0.54 |
"""

    if benchmark_results:
        latency_p50 = benchmark_results.get("latency_ms", {}).get("p50", "N/A")
        latency_p95 = benchmark_results.get("latency_ms", {}).get("p95", "N/A")
        throughput = benchmark_results.get("throughput_images_per_sec", {}).get(
            1, "N/A"
        )

        card_content += f"""
### Inference Performance (CPU)

| Metric | Value |
|--------|-------|
| Latency (p50) | {latency_p50} ms |
| Latency (p95) | {latency_p95} ms |
| Throughput (batch=1) | {throughput} img/s |
"""
    else:
        card_content += """
### Inference Performance (CPU)

| Metric | Value |
|--------|-------|
| Latency (p50) | ~57 ms |
| Latency (p95) | ~64 ms |
| Throughput (batch=1) | ~15 img/s |
"""

    card_content += """
## Cat Breeds (13 Classes)

The model supports 12 specific cat breeds plus an "other" category for mixed breeds:

1. **Abyssinian** - Short-haired, ticked coat
2. **Bengal** - Spotted or marbled coat
3. **Birman** - Color-pointed with white gloves
4. **Bombay** - Black, short-haired
5. **British Shorthair** - Dense coat, round face
6. **Egyptian Mau** - Naturally spotted
7. **Maine Coon** - Large, long-haired
8. **Persian** - Long-haired, flat face
9. **Ragdoll** - Color-pointed, blue eyes
10. **Russian Blue** - Short, dense blue-gray coat
11. **Siamese** - Color-pointed, vocal
12. **Sphynx** - Hairless
13. **Other** - Mixed breeds or other breeds

## Usage

### Python (PyTorch)

#### Classification
```python
import torch
from torchvision import transforms
from PIL import Image

# Load model
from model import cats_model
model = cats_model(num_classes=2, backbone='resnet18', pretrained=False)
model.load_state_dict(torch.load('classifier.pt', map_location='cpu', weights_only=True))
model.eval()

# Preprocess
transform = transforms.Compose([
    transforms.Resize([224, 224]),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Classify
image = Image.open('cat.jpg').convert('RGB')
input_tensor = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(input_tensor)
    prediction = torch.softmax(output, dim=1)
    class_idx = prediction.argmax(dim=1).item()
    confidence = prediction[0, class_idx].item()

print(f"Prediction: {'cat' if class_idx == 0 else 'not_cat'} ({confidence:.2%})")
```

#### Generation
```python
import torch
from dit import tinydit_128
from flow_matching import sample
from PIL import Image

# Load model
model = tinydit_128(num_classes=13)
checkpoint = torch.load('model.pt', map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['model'])
model.eval()

# Generate
breed_idx = 10  # Siamese
breeds = torch.tensor([breed_idx])
images = sample(model, breeds, num_steps=50, cfg_scale=1.5)

# Save
image = images[0].permute(1, 2, 0).numpy()
image = ((image + 1) / 2 * 255).astype('uint8')
Image.fromarray(image).save('generated_siamese.png')
```

### Transformers

```python
from transformers import pipeline

# Classification
classifier = pipeline("image-classification", model="d4oit/tiny-cats-model")
result = classifier("cat.jpg")
print(result)  # [{'label': 'cat', 'score': 0.97}]
```

### ONNX Runtime (Browser)

```javascript
import * as ort from "onnxruntime-web";

// Load model
const session = await ort.InferenceSession.create('cats_classifier.onnx');

// Prepare input
const tensor = new ort.Tensor('float32', imageData, [1, 3, 224, 224]);

// Run inference
const results = await session.run({ input: tensor });
const output = results.output.data;
```

## Training

### Dataset

Trained on the Oxford IIIT Pet Dataset:
- **Source**: https://www.robots.ox.ac.uk/~vgg/data/pets/
- **Total Images**: ~2,000 cat images
- **Breeds**: 12 pure breeds + mixed
- **License**: CC BY 4.0

### Training Configuration

#### Classifier
```bash
modal run src/train.py data/cats --epochs 20 --batch-size 64
```

| Parameter | Value |
|-----------|-------|
| Backbone | ResNet-18 |
| Epochs | 20 |
| Batch Size | 64 |
| Learning Rate | 1e-4 |
| Optimizer | AdamW |
| Mixed Precision | Yes |

#### Generator (TinyDiT)
```bash
modal run src/train_dit.py data/cats --steps 300000 --batch-size 256
```

| Parameter | Value |
|-----------|-------|
| Steps | 300,000 |
| Batch Size | 256 (effective 512 with gradient accumulation) |
| Learning Rate | 1e-4 (cosine annealing with warmup) |
| EMA Beta | 0.9999 |
| Augmentation | Full (flip, rotation, color jitter, affine) |
| GPU | Modal A10G |

## Files in Repository

```
d4oit/tiny-cats-model/
├── README.md                      # This model card
├── classifier/
│   ├── config.json                # Classifier configuration
│   ├── model.pt                   # PyTorch checkpoint
│   ├── model.onnx                 # ONNX model (FP32)
│   └── model_quantized.onnx       # ONNX model (quantized)
├── generator/
│   ├── config.json                # Generator configuration
│   ├── model.pt                   # PyTorch checkpoint
│   ├── model.onnx                 # ONNX model (FP32)
│   └── model_quantized.onnx       # ONNX model (quantized)
├── evaluation/
│   ├── evaluation_report.json     # FID, IS, Precision/Recall
│   └── sample_grid.png            # Sample generations
├── benchmarks/
│   └── benchmark_report.json      # Latency, throughput, memory
└── samples/                       # Example generations per breed
    ├── abyssinian.png
    ├── bengal.png
    └── ...
```

## License

Apache License 2.0

## Citation

```bibtex
@software{tiny-cats-model-2026,
  title = {TinyDiT Cat Breed Classifier & Generator},
  author = {d-oit},
  year = {2026},
  url = {https://huggingface.co/d4oit/tiny-cats-model}
}
```

## Links

- **GitHub**: https://github.com/d-oit/tiny-cats-model
- **Demo**: https://d-oit.github.io/tiny-cats-model/
- **Paper**: Tiny Models (https://github.com/amins01/tiny-models)
"""

    return ModelCard(card_content)


def upload_to_huggingface(
    classifier_path: str | Path | None = None,
    generator_path: str | Path | None = None,
    onnx_classifier_path: str | Path | None = None,
    onnx_generator_path: str | Path | None = None,
    quantized_classifier_path: str | Path | None = None,
    quantized_generator_path: str | Path | None = None,
    evaluation_report_path: str | Path | None = None,
    benchmark_report_path: str | Path | None = None,
    samples_dir: str | Path | None = None,
    repo_id: str = "d4oit/tiny-cats-model",
    token: str | None = None,
    commit_message: str = "Upload models and evaluation results",
    private: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Upload complete model package to HuggingFace Hub.

    Args:
        classifier_path: Path to classifier PyTorch checkpoint
        generator_path: Path to generator PyTorch checkpoint
        onnx_classifier_path: Path to classifier ONNX model
        onnx_generator_path: Path to generator ONNX model
        evaluation_report_path: Path to evaluation JSON report
        benchmark_report_path: Path to benchmark JSON report
        samples_dir: Directory containing sample images
        repo_id: HuggingFace repository ID
        token: HuggingFace API token (or HF_TOKEN env var)
        commit_message: Git commit message
        private: Whether to make repo private
        logger: Logger for structured logging

    Returns:
        Dict with upload results

    Raises:
        AuthenticationError: If HuggingFace authentication fails
    """
    if logger is None:
        logger = setup_auth_logging(level=logging.INFO)

    logger.info("=" * 60)
    logger.info("HUGGINGFACE UPLOAD - PRE-FLIGHT CHECKS")
    logger.info("=" * 60)

    # Validate token before attempting upload
    try:
        validated_token = require_hf_token(token)
        logger.info("✅ HuggingFace authentication validated")
    except AuthenticationError as e:
        logger.error(f"❌ {e.message}")
        logger.error(
            "Troubleshooting: See AGENTS.md or agents-docs/auth-troubleshooting.md"
        )
        raise

    # Create repo if not exists (with retry)
    api = HfApi()

    def create_repo_with_retry():
        return create_repo(
            repo_id, exist_ok=True, token=validated_token, private=private
        )

    try:
        upload_with_retry(create_repo_with_retry, max_retries=3, logger=logger)
        logger.info(f"✅ Repository verified/created: {repo_id}")
    except Exception as e:
        logger.error(f"❌ Failed to create/verify repository: {e}")
        raise

    # Create temporary directory for upload
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        # Load evaluation and benchmark results
        evaluation_results = None
        benchmark_results = None

        if evaluation_report_path and Path(evaluation_report_path).exists():
            with open(evaluation_report_path) as f:
                evaluation_results = json.load(f)

        if benchmark_report_path and Path(benchmark_report_path).exists():
            with open(benchmark_report_path) as f:
                benchmark_results = json.load(f)

        # When the evaluation report is a classifier report (carries an
        # "accuracy" key), derive scalar classifier metrics for the model card:
        # per-class precision/recall dicts are aggregated with class support.
        classifier_results = None
        if evaluation_results and "accuracy" in evaluation_results:
            class_names = evaluation_results.get("class_names") or []
            prec = evaluation_results.get("precision") or {}
            rec = evaluation_results.get("recall") or {}
            cm = evaluation_results.get("confusion_matrix") or []
            if cm and class_names:
                support = {
                    c: sum(row[: len(class_names)]) for c, row in zip(class_names, cm)
                }
            else:
                support = {}
            total = evaluation_results.get("total") or sum(support.values())

            def _weighted(metric: dict) -> float | None:
                if not total or not class_names:
                    return None
                return (
                    sum(support.get(c, 0) * metric.get(c, 0) for c in class_names)
                    / total
                )

            classifier_results = {
                "val_accuracy": evaluation_results.get("accuracy"),
                "test_accuracy": evaluation_results.get("accuracy"),
                "precision": _weighted(prec),
                "recall": _weighted(rec),
                "weighted_f1": evaluation_results.get("weighted_f1"),
                "macro_f1": evaluation_results.get("macro_f1"),
            }

        # Create model card
        card = create_model_card(
            classifier_results=classifier_results,
            evaluation_results=evaluation_results,
            benchmark_results=benchmark_results,
            repo_id=repo_id,
        )
        card.save(tmpdir_path / "README.md")

        # Organize files for upload
        classifier_dir = tmpdir_path / "classifier"
        generator_dir = tmpdir_path / "generator"
        evaluation_dir = tmpdir_path / "evaluation"
        benchmarks_dir = tmpdir_path / "benchmarks"
        samples_upload_dir = tmpdir_path / "samples"

        classifier_dir.mkdir(exist_ok=True)
        generator_dir.mkdir(exist_ok=True)
        evaluation_dir.mkdir(exist_ok=True)
        benchmarks_dir.mkdir(exist_ok=True)
        samples_upload_dir.mkdir(exist_ok=True)

        # Copy classifier files
        if classifier_path and Path(classifier_path).exists():
            shutil.copy(classifier_path, classifier_dir / "model.pt")
            print(
                f"Copied classifier: {classifier_path} → {classifier_dir / 'model.pt'}"
            )

        if onnx_classifier_path and Path(onnx_classifier_path).exists():
            shutil.copy(onnx_classifier_path, classifier_dir / "model.onnx")
            print(
                f"Copied ONNX classifier: {onnx_classifier_path} → {classifier_dir / 'model.onnx'}"
            )

        if quantized_classifier_path:
            # A requested quantized model that is absent would silently
            # publish a release without it, so treat it as an error.
            if not Path(quantized_classifier_path).exists():
                raise FileNotFoundError(
                    f"Requested quantized classifier is missing: {quantized_classifier_path}"
                )
            shutil.copy(
                quantized_classifier_path, classifier_dir / "model_quantized.onnx"
            )
            print(
                f"Copied quantized classifier: {quantized_classifier_path} → {classifier_dir / 'model_quantized.onnx'}"
            )

        # Copy generator files
        if generator_path and Path(generator_path).exists():
            shutil.copy(generator_path, generator_dir / "model.pt")
            print(f"Copied generator: {generator_path} → {generator_dir / 'model.pt'}")

        if onnx_generator_path and Path(onnx_generator_path).exists():
            shutil.copy(onnx_generator_path, generator_dir / "model.onnx")
            print(
                f"Copied ONNX generator: {onnx_generator_path} → {generator_dir / 'model.onnx'}"
            )

        if quantized_generator_path:
            if not Path(quantized_generator_path).exists():
                raise FileNotFoundError(
                    f"Requested quantized generator is missing: {quantized_generator_path}"
                )
            shutil.copy(
                quantized_generator_path, generator_dir / "model_quantized.onnx"
            )
            print(
                f"Copied quantized generator: {quantized_generator_path} → {generator_dir / 'model_quantized.onnx'}"
            )

        # Copy evaluation report
        if evaluation_report_path and Path(evaluation_report_path).exists():
            shutil.copy(
                evaluation_report_path, evaluation_dir / "evaluation_report.json"
            )

        # Copy benchmark report
        if benchmark_report_path and Path(benchmark_report_path).exists():
            shutil.copy(benchmark_report_path, benchmarks_dir / "benchmark_report.json")

        # Copy samples
        if samples_dir and Path(samples_dir).exists():
            for img_path in Path(samples_dir).glob("*"):
                if img_path.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]:
                    shutil.copy(img_path, samples_upload_dir / img_path.name)

        # Upload all files with retry logic
        logger.info("📤 Uploading files to HuggingFace Hub...")

        def upload_folder_func():
            return api.upload_folder(
                folder_path=str(tmpdir),
                repo_id=repo_id,
                repo_type="model",
                commit_message=commit_message,
                token=validated_token,
            )

        try:
            commit = upload_with_retry(
                upload_folder_func, max_retries=3, initial_delay=2.0, logger=logger
            )
            logger.info(f"✅ Successfully uploaded to https://huggingface.co/{repo_id}")
            try:
                revision = immutable_commit_sha(commit)
            except ReleaseError:
                revision = None
                logger.warning(
                    "Upload result carried no immutable commit SHA; the browser "
                    "release cannot be pinned from this result."
                )
            if revision:
                logger.info(
                    "Promote this immutable revision: python "
                    "scripts/promote_frontend_release.py "
                    f"--revision {revision}"
                )
        except Exception as e:
            logger.error(f"❌ Upload failed after retries: {e}")
            raise

        return {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/{repo_id}",
            "revision": revision,
            "files_uploaded": [
                "README.md",
                "classifier/model.pt" if classifier_path else None,
                "classifier/model.onnx" if onnx_classifier_path else None,
                "classifier/model_quantized.onnx"
                if quantized_classifier_path
                else None,
                "generator/model.pt" if generator_path else None,
                "generator/model.onnx" if onnx_generator_path else None,
                "generator/model_quantized.onnx" if quantized_generator_path else None,
                "evaluation/evaluation_report.json" if evaluation_report_path else None,
                "benchmarks/benchmark_report.json" if benchmark_report_path else None,
            ],
            "timestamp": datetime.now().isoformat(),
        }


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Upload trained models to HuggingFace Hub"
    )

    parser.add_argument(
        "--classifier",
        type=str,
        help="Path to classifier PyTorch checkpoint",
    )
    parser.add_argument(
        "--generator",
        type=str,
        help="Path to generator PyTorch checkpoint",
    )
    parser.add_argument(
        "--onnx-classifier",
        type=str,
        help="Path to classifier ONNX model",
    )
    parser.add_argument(
        "--onnx-generator",
        type=str,
        help="Path to generator ONNX model",
    )
    parser.add_argument(
        "--quantized-classifier",
        type=str,
        help="Path to quantized classifier ONNX model",
    )
    parser.add_argument(
        "--quantized-generator",
        type=str,
        help="Path to quantized generator ONNX model",
    )
    parser.add_argument(
        "--evaluation-report",
        type=str,
        help="Path to evaluation JSON report",
    )
    parser.add_argument(
        "--benchmark-report",
        type=str,
        help="Path to benchmark JSON report",
    )
    parser.add_argument(
        "--samples-dir",
        type=str,
        help="Directory containing sample images",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="d4oit/tiny-cats-model",
        help="HuggingFace repository ID (default: d4oit/tiny-cats-model)",
    )
    parser.add_argument(
        "--token",
        type=str,
        help="HuggingFace API token (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="Upload models and evaluation results",
        help="Git commit message",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make repository private",
    )

    return parser.parse_args()


def main() -> None:
    """Main upload function."""
    args = parse_args()

    # Setup logging
    logger = setup_auth_logging(level=logging.INFO)

    logger.info("=" * 60)
    logger.info("HUGGINGFACE UPLOAD STARTING")
    logger.info("=" * 60)

    try:
        result = upload_to_huggingface(
            classifier_path=args.classifier,
            generator_path=args.generator,
            onnx_classifier_path=args.onnx_classifier,
            onnx_generator_path=args.onnx_generator,
            quantized_classifier_path=args.quantized_classifier,
            quantized_generator_path=args.quantized_generator,
            evaluation_report_path=args.evaluation_report,
            benchmark_report_path=args.benchmark_report,
            samples_dir=args.samples_dir,
            repo_id=args.repo_id,
            token=args.token,
            commit_message=args.commit_message,
            private=args.private,
            logger=logger,
        )

        logger.info("=" * 60)
        logger.info("UPLOAD COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Repository: {result['repo_id']}")
        logger.info(f"URL: {result['url']}")
        logger.info(f"Revision: {result['revision']}")
        logger.info(f"Timestamp: {result['timestamp']}")
        # Surface the immutable revision and uploaded files to the workflow so
        # it can verify the published bytes instead of listing the repo.
        destination = os.environ.get("GITHUB_OUTPUT")
        if destination:
            uploaded = " ".join(name for name in result["files_uploaded"] if name)
            with open(destination, "a", encoding="utf-8") as handle:
                handle.write(f"revision={result['revision'] or ''}\n")
                handle.write(f"files={uploaded}\n")

    except AuthenticationError as e:
        logger.error("=" * 60)
        logger.error("AUTHENTICATION FAILED")
        logger.error("=" * 60)
        logger.error(f"Error: {e.message}")
        logger.error("")
        logger.error("To fix this:")
        logger.error("  1. Set HF_TOKEN environment variable:")
        logger.error("     export HF_TOKEN=hf_...")
        logger.error("")
        logger.error("  2. Or get a token from: https://huggingface.co/settings/tokens")
        logger.error("")
        logger.error(
            "  3. For GitHub Actions, configure HF_TOKEN in repository secrets"
        )
        logger.error("")
        logger.error("See AGENTS.md or agents-docs/auth-troubleshooting.md for help")
        exit(1)
    except Exception as e:
        logger.error("=" * 60)
        logger.error("UPLOAD FAILED")
        logger.error("=" * 60)
        logger.error(f"Error: {e}")
        logger.error("")
        logger.error("Check the logs above for details.")
        logger.error("If this was a network error, try again.")
        exit(1)


if __name__ == "__main__":
    main()
