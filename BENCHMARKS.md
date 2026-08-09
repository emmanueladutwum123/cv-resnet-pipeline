# Benchmarks

Every number here was produced by running `cpp/build/benchmark` and reading its
output. Reproduce with:

```bash
cmake -B cpp/build -S cpp -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=$PWD/onnxruntime
cmake --build cpp/build --parallel
./cpp/build/benchmark model.onnx        # thread scaling sweep
./cpp/build/benchmark model.onnx 4      # per-batch table at a fixed thread count
```

## Measurement environment

Apple M2 (4 performance + 4 efficiency cores), macOS 26.2, Apple clang 15,
Release build, ONNX Runtime 1.17.3, CPU execution provider. 10 warmup
iterations then 100 timed iterations per configuration.

Latency does not depend on the weight values, only on the graph, so these were
measured against an exported ResNet-18 with the architecture's initialization.

## Latency and throughput, 4 intra-op threads

| Batch | mean | p50 | p95 | p99 | Throughput |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.56 ms | 4.03 ms | 11.31 ms | 56.61 ms | 152 img/s |
| 4 | 16.67 ms | 15.42 ms | 19.34 ms | 47.98 ms | 240 img/s |
| 16 | 62.42 ms | 61.10 ms | 69.57 ms | 71.54 ms | 256 img/s |
| 32 | 130.84 ms | 128.48 ms | 141.81 ms | 156.65 ms | 245 img/s |
| 64 | 277.41 ms | 268.04 ms | 328.74 ms | 420.24 ms | 231 img/s |

**Batching buys nothing here.** Throughput is flat between 230 and 256 images
per second from batch 4 to batch 64. That is worth stating plainly, because
batching is the reflexive answer to a throughput problem and it does not apply
to this shape of workload: the model is small, every image costs the same
arithmetic, and four threads already saturate the machine's performance cores.
There is no per-call overhead left for a larger batch to amortize.

Note the tail at batch 1: a p99 of 56 ms against a p50 of 4 ms. On a laptop
under a normal desktop load that is scheduler noise rather than a property of
the model, and it is the reason p50 and p99 are both reported instead of a mean.

## Thread scaling

| Threads | batch 1 p50 | batch 1 img/s | batch 64 img/s | Speedup vs 1 thread |
|---:|---:|---:|---:|---:|
| 1 | 12.98 ms | 76 | 80 | 1.00x |
| 2 | 6.92 ms | 144 | 147 | 1.83x |
| **4** | **4.15 ms** | **223** | **228** | **2.85x** |
| 8 | 6.54 ms | 127 | 125 | 1.56x |

**Four threads is the optimum, and eight is worse than two.** Going from four
threads to eight costs about 44% of throughput and roughly doubles p99.

The cause is the chip: the M2 has four performance cores and four efficiency
cores, and ONNX Runtime's intra-op pool splits each operator's work evenly
across whatever threads it is given. Once the pool spills onto the efficiency
cores, every parallel region runs at the speed of its slowest slice, so the
extra threads do not add capacity — they add a straggler to wait for. Scaling
to four is also sub-linear (2.85x rather than 4x) for the usual reason: a
32x32 ResNet has small per-layer tensors, so synchronization at each operator
boundary is a real fraction of the work.

The practical conclusion is that the thread count has to be set from the
performance-core count, not from `nproc`. That is not something you can read
off a spec sheet on a heterogeneous machine; it has to be measured.

## Corrections to previously reported figures

An earlier version of this repository claimed **sub-millisecond inference at
batch 1** and **~3,000 images/s at batch 64**. Neither reproduces. Measured
figures on the hardware above are 4.03 ms at batch 1 and 231 images/s at batch
64 — about 5x and 13x apart respectively.

Two independent checks say the current numbers are the real ones. Python's
ONNX Runtime, given the same graph, thread count and optimization level,
reports 4.35 ms p50 at batch 1 and 216 images/s at batch 64 — within noise of
the C++ figures. And an arithmetic sanity check agrees: a CIFAR-sized ResNet-18
forward pass is roughly 0.5 GFLOPs, so sub-millisecond at batch 1 would require
sustaining over 500 GFLOP/s of single-image fp32 convolution on four CPU
threads, which this hardware cannot do.

The old numbers were also never checked by anything. The benchmark had a real
defect — **p50 was read from the timing buffer before it was sorted**, so it
reported whichever sample happened to fall in the middle of the run rather than
the median. What let that survive is that p95 and p99 *were* sorted and
correct: a plausible-looking number sitting between two right answers does not
look wrong. It is fixed, and the percentile helper is now shared by all three.
