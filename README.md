# CV ResNet Pipeline — PyTorch training, C++ ONNX Runtime serving

End-to-end computer vision pipeline: train ResNet-18 from scratch on CIFAR-10,
export it to ONNX, and serve it from a C++ ONNX Runtime binary — with the
parity and performance work that a serving path actually needs.

[![CI](https://github.com/emmanueladutwum123/cv-resnet-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/emmanueladutwum123/cv-resnet-pipeline/actions/workflows/ci.yml)

```
CIFAR-10 (50K images)
    ↓ RandomCrop, HorizontalFlip, ColorJitter
ResNet-18 (11.2M params) — trained from scratch
    ↓ Nesterov SGD, cosine LR, label smoothing 0.1
    ↓ torch.onnx.export (opset 17, dynamic batch axis)
ONNX graph
    ↓ 17 tests: PyTorch ↔ ONNX parity, dynamic batching, export-mode safety
    ↓ C++ ONNX Runtime, ORT_ENABLE_ALL, tuned thread count
Served model — 4.03 ms p50 at batch 1, 231 img/s at batch 64 (M2 CPU)
```

## What is worth looking at

**The parity tests** (`python/test_onnx_parity.py`). Export is a translation
step, and translation steps are where serving stacks quietly diverge from
training. Nothing in a shape test would notice if `torch.onnx.export` produced a
graph that computes something else. These check that PyTorch and ONNX Runtime
agree numerically (measured ~8e-7), that the declared dynamic batch axis
genuinely works at batch 1 through 64, that a sample scores identically alone
and inside a batch — the property dynamic batching in a server depends on — and
that predicted classes match, which is what a classifier has to preserve.

**The thread-count finding** ([BENCHMARKS.md](BENCHMARKS.md)). Four intra-op
threads is optimal at 2.85x single-threaded; **eight threads is worse than
two**, costing 44% of throughput. The M2 has four performance and four
efficiency cores, and ONNX Runtime splits each operator evenly across whatever
pool it is given, so once the pool spills onto efficiency cores every parallel
region waits on its slowest slice. Thread count has to come from the
performance-core count, not from `nproc` — which is not readable off a spec
sheet and has to be measured.

**Batching buys nothing here.** Throughput is flat at 230–256 img/s from batch
4 to batch 64. Batching is the reflexive answer to a throughput problem and it
does not apply to this workload: the model is small, every image costs the same
arithmetic, and four threads already saturate the performance cores.

## Results

| Metric | Value | Verified by |
|---|---|---|
| PyTorch ↔ ONNX agreement | ~8e-7 max abs | `pytest python/` in CI |
| C++ vs PyTorch prediction | identical class | CI, end to end |
| Latency, batch 1 | 4.03 ms p50 | `benchmark` on M2 CPU |
| Throughput, batch 64 | 231 img/s | `benchmark` on M2 CPU |
| Optimal intra-op threads | 4 (2.85x over 1) | thread sweep |
| Test accuracy, 3 epochs | **78.26%** | recorded run, [TRAINING.md](TRAINING.md) |
| Test accuracy, 100 epochs | ~92% (recipe target) | **not verified here** |

Full latency tables, thread scaling, and the measurement environment are in
[BENCHMARKS.md](BENCHMARKS.md).

### On accuracy

The training recipe targets ~92% test accuracy over 100 epochs. **That is a
target from the recipe, not a figure this repository verifies** — no checkpoint
is shipped, and CI deliberately does not train, because a six-hour run is not
something a pull request should wait on.

What *is* verified is that the pipeline learns. A recorded 3-epoch run reaches
**78.26%** test accuracy, with validation tracking training rather than
diverging, and produces a checkpoint the export path consumes end to end —
`export.py` reports 1.669e-06 max divergence from PyTorch on those trained
weights, and the C++ binary serves the result. Full log in
[TRAINING.md](TRAINING.md).

Re-derive the 92% yourself with `python python/train.py --epochs 100` before
quoting it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest python/ -v                      # 17 tests, no training required
python python/train.py --epochs 100    # full recipe
python python/export.py --checkpoint checkpoints/resnet18_cifar10.pt --out model.onnx
```

## C++ inference

```bash
ORT=1.17.3
curl -fsSL -o ort.tgz \
  "https://github.com/microsoft/onnxruntime/releases/download/v$ORT/onnxruntime-osx-arm64-$ORT.tgz"
mkdir -p ort-extract && tar xf ort.tgz -C ort-extract
mv "$(find ort-extract -mindepth 1 -maxdepth 2 -type d -name 'onnxruntime-*' | head -1)" onnxruntime

cmake -B cpp/build -S cpp -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=$PWD/onnxruntime
cmake --build cpp/build --parallel

./cpp/build/inference model.onnx       # classify one image
./cpp/build/benchmark model.onnx       # thread scaling sweep
./cpp/build/benchmark model.onnx 4     # per-batch table at a fixed thread count
```

The extraction looks roundabout for a reason. The release tarballs are not laid
out consistently: the macOS archive prefixes its paths with `./` and needs
`--strip-components=2`, the Linux one does not and needs `1`. A hardcoded count
is therefore wrong on one platform or the other — it silently leaves a nested
directory and CMake fails with "ONNX Runtime not found". Finding the single
top-level directory works on both.

Replace `osx-arm64` with `linux-x64` on Linux. CI runs this exact path, which
is how the platform difference was found in the first place.

## Implementation notes

- **ResNet-18 from scratch** — BasicBlock with projection shortcuts, Kaiming
  initialization, CIFAR stem (3x3, stride 1, no max-pool) rather than the
  ImageNet stem, which would throw away most of a 32x32 input immediately.
- **Export pins `dynamo=False`.** PyTorch 2.9 changed the default to the
  dynamo exporter, which needs the optional `onnxscript` package and replaces
  `dynamic_axes` with `dynamic_shapes`. Leaving the choice implicit means the
  export silently changes behaviour, or stops working, depending on which
  PyTorch a machine happens to have.
- **Input and output tensor names live in one place** (`export.py`). The C++
  binaries bind to those strings, so a rename breaks serving at runtime rather
  than at build time.
- **CI runs the binaries, not just the build.** The rpath was wrong for a long
  time and the build stayed green throughout, because nothing ever loaded the
  shared library.

## Tests

17 tests. `python/test_model.py` covers architecture — output shapes, parameter
count, residual block shape handling, gradient flow, batch independence.
`python/test_onnx_parity.py` covers the serving path — numerical parity,
dynamic batching, determinism, per-sample invariance under batching, and that
BatchNorm training semantics would change the graph by order 1 if they ever
leaked into an export.

## Stack

Python 3.11 · PyTorch · torchvision · ONNX · ONNX Runtime 1.17 · pytest
C++17 · CMake · GitHub Actions
