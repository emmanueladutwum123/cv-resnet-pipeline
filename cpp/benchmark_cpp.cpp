#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

// Nearest-rank percentile over an already-sorted sample. The index is clamped
// so that p99 of 100 samples is the largest value rather than one past the end.
double percentile(const std::vector<double>& sorted, double fraction) {
    if (sorted.empty()) {
        return 0.0;
    }
    const auto count = static_cast<long>(sorted.size());
    long rank = static_cast<long>(std::ceil(fraction * static_cast<double>(count))) - 1;
    rank = std::max<long>(0, std::min<long>(rank, count - 1));
    return sorted[static_cast<std::size_t>(rank)];
}

void benchmark(Ort::Session& session, int batch_size, int warmup = 10, int iters = 100) {
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::vector<float> input(batch_size * 3 * 32 * 32, 0.5f);
    std::array<int64_t, 4> shape = {batch_size, 3, 32, 32};

    const char* in_names[]  = {"input"};
    const char* out_names[] = {"logits"};

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        auto tensor = Ort::Value::CreateTensor<float>(
            mem_info, input.data(), input.size(), shape.data(), shape.size());
        session.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
    }

    // Timed runs
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto tensor = Ort::Value::CreateTensor<float>(
            mem_info, input.data(), input.size(), shape.data(), shape.size());
        session.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
        auto t1 = std::chrono::high_resolution_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();

    // Every percentile is read after the sort. Previously p50 was taken from
    // the unsorted buffer, so it reported whichever sample happened to land in
    // the middle of the run rather than the median. What let that survive is
    // that p95 and p99 were sorted and correct -- a plausible-looking p50
    // sitting between two right answers is not obviously wrong.
    std::sort(times.begin(), times.end());
    double p50 = percentile(times, 0.50);
    double p95 = percentile(times, 0.95);
    double p99 = percentile(times, 0.99);
    double throughput = 1000.0 * batch_size / mean;

    std::cout << std::fixed << std::setprecision(2)
              << "  batch=" << std::setw(3) << batch_size
              << "  mean=" << std::setw(7) << mean << "ms"
              << "  p50="  << std::setw(7) << p50  << "ms"
              << "  p95="  << std::setw(7) << p95  << "ms"
              << "  p99="  << std::setw(7) << p99  << "ms"
              << "  throughput=" << std::setw(8) << throughput << " img/s\n";
}

Ort::Session open(Ort::Env& env, const char* model_path, int threads) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return Ort::Session(env, model_path, opts);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx> [intra_op_threads]\n"
                  << "  Omit the thread count to run a scaling sweep.\n";
        return 1;
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "benchmark");

    if (argc >= 3) {
        const int threads = std::atoi(argv[2]);
        Ort::Session session = open(env, argv[1], threads);
        std::cout << "=== ONNX Runtime, ResNet-18 CIFAR-10, " << threads
                  << " intra-op threads ===\n";
        for (int bs : {1, 4, 16, 32, 64}) {
            benchmark(session, bs);
        }
        return 0;
    }

    // Thread scaling is the measurement worth having by default: it is where
    // the interesting result lives, and it is not something you can guess from
    // the core count.
    std::cout << "=== ONNX Runtime, ResNet-18 CIFAR-10 — intra-op thread sweep ===\n";
    for (int threads : {1, 2, 4, 8}) {
        std::cout << "-- " << threads << " thread(s)\n";
        Ort::Session session = open(env, argv[1], threads);
        for (int bs : {1, 64}) {
            benchmark(session, bs);
        }
    }
    return 0;
}
