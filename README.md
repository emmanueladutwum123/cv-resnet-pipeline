# CV ResNet Pipeline — Python + C++ ONNX Inference

End-to-end computer vision pipeline: train ResNet-18 from scratch on CIFAR-10, export to ONNX, and deploy with a C++ ONNX Runtime inference server achieving **sub-millisecond latency**.

## Architecture Overview

```
CIFAR-10 (50K images)
    ↓ Data augmentation (RandomCrop, HorizontalFlip, ColorJitter)
ResNet-18 (11M params) — trained from scratch
    ↓ 100 epochs, SGD + cosine LR, label smoothing
~92% Test Accuracy
    ↓ torch.onnx.export (opset 17)
ONNX Model
    ↓ C++ ONNX Runtime (ORT_ENABLE_ALL graph optimizations)
<1ms inference (batch=1, CPU, 4 threads)
```

## Results

| Metric | Value |
|--------|-------|
| Test accuracy | ~92% |
| C++ inference (batch=1) | <1ms |
| C++ throughput (batch=64) | ~3,000 img/s |
| Model size (ONNX) | ~43MB |

## ResNet-18 Architecture (CIFAR-10 variant)

```
3×32×32 → Conv(64,3×3) → BN → ReLU
→ Layer1: 2× BasicBlock(64)
→ Layer2: 2× BasicBlock(128, stride=2)
→ Layer3: 2× BasicBlock(256, stride=2)
→ Layer4: 2× BasicBlock(512, stride=2)
→ AdaptiveAvgPool → FC(512→10)
```

## Python Quick Start

```bash
pip install torch torchvision onnx onnxruntime pytest

# Train ResNet-18 on CIFAR-10
python python/train.py --epochs 100

# Export to ONNX
python python/export.py --checkpoint checkpoints/resnet18_cifar10.pt

# Run tests
pytest python/test_model.py -v
```

## C++ Inference (requires ONNX Runtime)

```bash
# Download ONNX Runtime
wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.3/onnxruntime-osx-arm64-1.17.3.tgz
tar xf onnxruntime-osx-arm64-1.17.3.tgz -C onnxruntime --strip-components=1

# Build
cmake -B cpp/build -S cpp -DONNXRUNTIME_DIR=$(pwd)/onnxruntime
cmake --build cpp/build --parallel

# Single inference
cpp/build/inference model.onnx

# Benchmark (batch sizes 1, 4, 16, 32, 64)
cpp/build/benchmark_cpp model.onnx
```

## Key Implementation Details

- **Kaiming initialization** for Conv layers, ones/zeros for BatchNorm
- **Label smoothing (0.1)** and **Nesterov SGD** for better generalization
- **Mixed-precision training** with `torch.cuda.amp.GradScaler` on CUDA
- **ONNX opset 17** with dynamic batch axis for flexible deployment
- **C++ ONNX Runtime** with `ORT_ENABLE_ALL` graph optimization and 4 intra-op threads
- **Latency benchmarking** — mean, p50, p95, p99 across 100 runs per batch size

## Tech Stack

Python 3.11 · PyTorch 2.1 · torchvision · ONNX Runtime 1.17  
C++17 · CMake · GitHub Actions CI
