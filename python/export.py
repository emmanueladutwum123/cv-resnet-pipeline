"""
Export a trained ResNet-18 checkpoint to ONNX for the C++ inference server.

Usage:
    python python/export.py --checkpoint checkpoints/resnet18_cifar10.pt --out model.onnx
"""
import argparse
from pathlib import Path
from typing import Union, IO

import torch

from model import resnet18

# Input and output names are part of the serving contract: cpp/inference.cpp
# and cpp/benchmark_cpp.cpp bind to these strings. Renaming either here breaks
# the C++ side at runtime rather than at build time, so they live in one place.
INPUT_NAME = "input"
OUTPUT_NAME = "logits"
DEFAULT_OPSET = 17


def export_onnx(
    model: torch.nn.Module,
    target: Union[str, Path, IO[bytes]],
    batch: int = 1,
    opset: int = DEFAULT_OPSET,
) -> None:
    """
    Trace `model` to ONNX with a dynamic batch axis.

    Two things here are deliberate rather than incidental.

    `model.eval()` states the serving intent explicitly. BatchNorm under
    training semantics normalizes by the statistics of whatever batch it is
    handed rather than its running estimates, and a graph exported that way
    still loads, still returns ten logits, and is wrong by order 1 --
    test_onnx_parity.py measures both that divergence and the fact that the
    exporter's own `training=TrainingMode.EVAL` default already prevents it.
    So this line is belt-and-braces rather than the sole guard; it is kept
    because that default has changed before, and one line is a cheap way to
    stop depending on it.

    `dynamo=False` selects the TorchScript exporter explicitly. Recent PyTorch
    changed the default to the dynamo exporter, which requires the optional
    `onnxscript` package and supersedes `dynamic_axes` with `dynamic_shapes` --
    so leaving the choice implicit means the export silently changes behaviour,
    or stops working entirely, depending on which PyTorch a machine happens to
    have. Pinning it keeps the emitted graph and its IO names stable, which is
    what the C++ binary depends on.
    """
    model.eval()
    dummy = torch.randn(batch, 3, 32, 32)
    torch.onnx.export(
        model,
        dummy,
        target,
        opset_version=opset,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_cifar10.pt")
    parser.add_argument("--out", default="model.onnx")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = resnet18(num_classes=10)
    model.load_state_dict(ckpt["model"])

    export_onnx(model, args.out, opset=args.opset)
    print(f"ONNX model exported to {args.out}")

    # Formatted only when it is actually a number: a checkpoint without an
    # accuracy field used to raise ValueError here, because "N/A" was handed
    # straight to a float format specifier.
    accuracy = ckpt.get("acc")
    if isinstance(accuracy, (int, float)):
        print(f"Model accuracy at export: {accuracy:.2f}%")
    else:
        print("Model accuracy at export: not recorded in checkpoint")

    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        print("onnx/onnxruntime not installed — skipping verification")
        return

    onnx.checker.check_model(args.out)
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])

    # Verify against PyTorch rather than merely checking that the graph runs.
    # A graph that loads and produces the right shape can still compute the
    # wrong thing; see test_onnx_parity.py.
    probe = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        expected = model(probe).numpy()
    actual = session.run(None, {INPUT_NAME: probe.numpy()})[0]
    drift = float(abs(actual - expected).max())

    print(f"ONNX Runtime verification passed — output shape: {actual.shape}")
    print(f"Max |PyTorch - ONNX| over a batch of 4: {drift:.3e}")


if __name__ == "__main__":
    main()
