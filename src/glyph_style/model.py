"""Inference wrapper supporting ONNX Runtime and PyTorch/timm checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocess import MEAN, SIZE, STD, prepare, tensor
from .schema import Prediction
from .taxonomy import default_taxonomy

#: Minimum second-choice probability for emitting an adjacent `style_alt`.
ALT_PROB_THRESHOLD = 0.25


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


class StyleClassifier:
    """Predict style probabilities (and adjacent `style_alt`) for single-character crops."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "auto",
        size: int | None = None,
        prepare_mode: str = "binarise",
        alt_threshold: float = ALT_PROB_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.prepare_mode = prepare_mode
        self.alt_threshold = alt_threshold
        self.mean = MEAN
        self.std = STD
        self.temperature = 1.0
        self._taxonomy = default_taxonomy()
        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            self._init_onnx(device=device, size=size)
        elif suffix in (".pt", ".pth"):
            self._init_torch(device=device, size=size)
        else:
            raise ValueError(f"unsupported model format: {self.model_path.suffix!r} (expected .onnx or .pt)")

    def _init_onnx(self, *, device: str, size: int | None) -> None:
        import onnxruntime as ort

        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"ONNX model card sidecar not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = list(meta["classes"])
        self.size: int = int(size or meta.get("size", SIZE))
        self.prepare_mode = str(meta.get("prepare_mode", self.prepare_mode))
        self.mean = float(meta.get("mean", MEAN))
        self.std = float(meta.get("std", STD))
        self.temperature = max(1e-3, float(meta.get("temperature", 1.0)))
        self.backend = "onnx"

        available = ort.get_available_providers()
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self._session = ort.InferenceSession(str(self.model_path), providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    def _init_torch(self, *, device: str, size: int | None) -> None:
        import timm
        import torch

        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self._device = resolved
        state = torch.load(self.model_path, map_location=resolved, weights_only=True)
        self.classes = list(state["classes"])
        self.size = int(size or state.get("size", SIZE))
        self.prepare_mode = str(state.get("prepare_mode", self.prepare_mode))
        self.mean = float(state.get("mean", MEAN))
        self.std = float(state.get("std", STD))
        self.temperature = max(1e-3, float(state.get("temperature", 1.0)))
        self.backend = "torch"
        self._model = timm.create_model(
            state["checkpoint"],
            pretrained=False,
            num_classes=len(self.classes),
        )
        self._model.load_state_dict(state["model"])
        self._model.to(resolved).eval()

    def predict_batch(self, items: list[tuple[str, str, Image.Image]]) -> list[Prediction]:
        """Run inference on `(sample_id, image_ref, pil_image)` tuples."""
        if not items:
            return []
        arrays = [
            tensor(
                prepare(img, size=self.size, mode=self.prepare_mode),
                mean=self.mean,
                std=self.std,
            )
            for _, _, img in items
        ]
        batch = np.stack(arrays, axis=0)
        if self.backend == "onnx":
            logits = self._session.run(None, {self._input_name: batch})[0]
        else:
            import torch

            with torch.no_grad():
                x = torch.as_tensor(batch, device=self._device)
                logits = self._model(x).float().cpu().numpy()

        probs = _softmax(logits / self.temperature)
        results: list[Prediction] = []
        for (sample_id, image_ref, _), row in zip(items, probs, strict=True):
            order = np.argsort(row)[::-1]
            top1_label = self.classes[int(order[0])]
            style_alt = ""
            if len(order) > 1:
                top2_idx = int(order[1])
                top2_label = self.classes[top2_idx]
                if (
                    float(row[top2_idx]) >= self.alt_threshold
                    and self._taxonomy.is_valid(top1_label)
                    and self._taxonomy.is_valid(top2_label)
                    and self._taxonomy.are_adjacent(top1_label, top2_label)
                ):
                    style_alt = top2_label
            results.append(
                Prediction(
                    id=sample_id,
                    image=image_ref,
                    style=top1_label,
                    style_alt=style_alt,
                    probabilities={
                        name: round(float(score), 4)
                        for name, score in zip(self.classes, row, strict=True)
                    },
                    model=self.model_path.name,
                )
            )
        return results
