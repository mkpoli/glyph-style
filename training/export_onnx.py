"""Export a trained PyTorch checkpoint (`best.pt`) to ONNX + JSON metadata sidecar."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Input .pt checkpoint from train_baseline.py")
    parser.add_argument("--out", type=Path, required=True, help="Output .onnx path")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import timm
    import torch

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    classes = list(state["classes"])
    size = int(state.get("size", 128))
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
        "checkpoint": state["checkpoint"],
        "size": size,
        "prepare_mode": state.get("prepare_mode", "binarise"),
        "level": state.get("level", "coarse"),
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported {args.out} ({len(classes)} classes, size={size})")


if __name__ == "__main__":
    main()
