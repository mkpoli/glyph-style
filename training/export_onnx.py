"""Export a trained PyTorch checkpoint (`best.pt`) to ONNX + JSON model card sidecar."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from glyph_style.preprocess import MEAN, SIZE, STD
from glyph_style.taxonomy import default_taxonomy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Input .pt checkpoint from train_baseline.py")
    parser.add_argument("--out", type=Path, required=True, help="Output .onnx path")
    parser.add_argument("--licence", default="CC BY-SA 4.0", help="Weight licence string for model card")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import timm
    import torch

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = list(state["classes"])
    size = int(state.get("size", SIZE))
    model = timm.create_model(state["checkpoint"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(state["model"])
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
    )
    meta = {
        "classes": classes,
        "taxonomy_version": int(state.get("taxonomy_version", default_taxonomy().version)),
        "backbone": state["checkpoint"],
        "size": size,
        "prepare_mode": state.get("prepare_mode", "binarise"),
        "mean": float(state.get("mean", MEAN)),
        "std": float(state.get("std", STD)),
        "temperature": float(state.get("temperature", 1.0)),
        "level": state.get("level", "coarse"),
        "manifest_sha256": state.get("manifest_sha256", ""),
        "licence": args.licence,
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported {args.out} ({len(classes)} classes, size={size})")


if __name__ == "__main__":
    main()
