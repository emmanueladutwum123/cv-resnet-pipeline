"""
Export trained ResNet-18 checkpoint to ONNX format for C++ inference.

Usage:
    python python/export.py --checkpoint checkpoints/resnet18_cifar10.pt --out model.onnx
"""
import argparse
import torch
from pathlib import Path
from model import resnet18


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/resnet18_cifar10.pt")
    parser.add_argument("--out",        default="model.onnx")
    parser.add_argument("--opset",      type=int, default=17)
    args = parser.parse_args()

    ckpt  = torch.load(args.checkpoint, map_location="cpu")
    model = resnet18(num_classes=10)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        opset_version     = args.opset,
        input_names       = ["input"],
        output_names      = ["logits"],
        dynamic_axes      = {"input": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding = True,
    )
    print(f"ONNX model exported to {args.out}")
    print(f"Model accuracy at export: {ckpt.get('acc', 'N/A'):.2f}%")

    # Verify round-trip
    try:
        import onnx, onnxruntime as ort
        onnx.checker.check_model(args.out)
        sess = ort.InferenceSession(args.out)
        inp  = dummy.numpy()
        out  = sess.run(None, {"input": inp})[0]
        print(f"ONNX Runtime verification passed — output shape: {out.shape}")
    except ImportError:
        print("onnx/onnxruntime not installed — skipping verification")


if __name__ == "__main__":
    main()
