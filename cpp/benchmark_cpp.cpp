#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>
#include <algorithm>
#include <iomanip>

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
    double p50  = times[iters / 2];
    std::sort(times.begin(), times.end());
    double p95  = times[static_cast<int>(iters * 0.95)];
    double p99  = times[static_cast<int>(iters * 0.99)];
    double throughput = 1000.0 * batch_size / mean;

    std::cout << std::fixed << std::setprecision(2)
              << "  batch=" << std::setw(3) << batch_size
              << "  mean=" << std::setw(7) << mean << "ms"
              << "  p50="  << std::setw(7) << p50  << "ms"
              << "  p95="  << std::setw(7) << p95  << "ms"
              << "  p99="  << std::setw(7) << p99  << "ms"
              << "  throughput=" << std::setw(8) << throughput << " img/s\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx>\n";
        return 1;
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "benchmark");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session session(env, argv[1], opts);

    std::cout << "=== C++ ONNX Runtime Benchmark — ResNet-18 CIFAR-10 ===\n";
    for (int bs : {1, 4, 16, 32, 64}) {
        benchmark(session, bs);
    }
    return 0;
}
