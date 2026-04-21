#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <string>
#include <array>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cassert>

static const std::array<const char*, 10> CIFAR10_CLASSES = {
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
};

// Normalize a raw pixel buffer (H x W x C uint8) to NCHW float tensor [0,1] with CIFAR-10 stats
std::vector<float> preprocess(const std::vector<uint8_t>& pixels, int H, int W) {
    static const float mean[3] = {0.4914f, 0.4822f, 0.4465f};
    static const float std[3]  = {0.2470f, 0.2435f, 0.2616f};
    std::vector<float> tensor(3 * H * W);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < H * W; ++i)
            tensor[c * H * W + i] = (pixels[i * 3 + c] / 255.0f - mean[c]) / std[c];
    return tensor;
}

int classify(Ort::Session& session, const std::vector<float>& input, int H = 32, int W = 32) {
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::array<int64_t, 4> shape = {1, 3, H, W};
    auto tensor = Ort::Value::CreateTensor<float>(
        mem_info, const_cast<float*>(input.data()), input.size(), shape.data(), shape.size());

    const char* in_names[]  = {"input"};
    const char* out_names[] = {"logits"};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);

    float* logits = outputs[0].GetTensorMutableData<float>();
    int64_t n_classes = outputs[0].GetTensorTypeAndShapeInfo().GetShape()[1];
    return static_cast<int>(std::max_element(logits, logits + n_classes) - logits);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx>\n";
        return 1;
    }
    std::string model_path = argv[1];

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cv-resnet");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    Ort::Session session(env, model_path.c_str(), opts);
    std::cout << "Model loaded: " << model_path << "\n";

    // Demo: synthetic CIFAR-10 sized image (all-gray)
    std::vector<uint8_t> fake_img(32 * 32 * 3, 128);
    auto input = preprocess(fake_img, 32, 32);

    auto t0  = std::chrono::high_resolution_clock::now();
    int cls  = classify(session, input);
    auto t1  = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "Predicted class: " << cls << " (" << CIFAR10_CLASSES[cls] << ")\n";
    std::cout << "Inference time:  " << ms << " ms\n";

    return 0;
}
