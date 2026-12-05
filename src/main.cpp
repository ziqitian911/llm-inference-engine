#include <chrono>
#include <iostream>
#include <vector>

#include "gpt2.h"
#include "loader.h"

#ifdef USE_CUDA
#include "gpt2_cuda.h"
#endif

// print ids on one line, ready to paste into the Python decoder
static void print_ids(const std::vector<int> &ids)
{
    for (int id : ids)
    {
        std::cout << id << " ";
    }
    std::cout << std::endl;
}

int main()
{
    auto m = load_model("model/gpt2.bin");
    const std::vector<int> prompt = {15496, 11, 995, 0}; // "Hello, world!"

    // greedy decoding: must match PyTorch exactly
    const std::vector<int> expected = {15496, 11, 995, 0, 198, 198, 40, 1101, 7926, 11, 475, 314,
                                       1101, 407, 1654, 644, 284, 466, 13, 198, 198, 40, 1101, 7926};

    auto start = std::chrono::steady_clock::now();
    std::vector<int> greedy = generate(prompt, m, 20);
    auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();

    std::cout << "greedy:  ";
    print_ids(greedy);
    std::cout << "matches PyTorch: " << (greedy == expected ? "yes" : "NO") << std::endl;
    std::cout << "time: " << seconds << " s, " << 20 / seconds << " tokens/s" << std::endl;

    // sampling with top_k = 1 leaves one candidate, so it must equal greedy
    std::vector<int> top1 = generate(prompt, m, 20, 0.8f, 1, 1.0f);
    std::cout << "top_k=1 equals greedy: " << (top1 == greedy ? "yes" : "NO") << std::endl;

    // real sampling (seed is fixed, so the output is the same every run)
    std::vector<int> sampled = generate(prompt, m, 40, 0.8f, 50, 0.9f);
    std::cout << "sampled: ";
    print_ids(sampled);

#ifdef USE_CUDA
    // ---- same checks on the GPU ----
    std::cout << "\n[GPU]" << std::endl;

    start = std::chrono::steady_clock::now();
    GPT2Cuda gpu(m); // weights cross PCIe once, here
    end = std::chrono::steady_clock::now();
    std::cout << "upload weights: " << std::chrono::duration<double>(end - start).count() << " s" << std::endl;

    // first run pays one-time costs (cuBLAS setup, first kernel launches); time the second
    gpu.generate(prompt, 20);

    start = std::chrono::steady_clock::now();
    std::vector<int> gpu_greedy = gpu.generate(prompt, 20);
    end = std::chrono::steady_clock::now();
    const double gpu_seconds = std::chrono::duration<double>(end - start).count();

    std::cout << "greedy:  ";
    print_ids(gpu_greedy);
    std::cout << "matches PyTorch: " << (gpu_greedy == expected ? "yes" : "NO") << std::endl;
    std::cout << "time: " << gpu_seconds << " s, " << 20 / gpu_seconds << " tokens/s" << std::endl;

    std::vector<int> gpu_top1 = gpu.generate(prompt, 20, 0.8f, 1, 1.0f);
    std::cout << "top_k=1 equals greedy: " << (gpu_top1 == gpu_greedy ? "yes" : "NO") << std::endl;

    std::vector<int> gpu_sampled = gpu.generate(prompt, 40, 0.8f, 50, 0.9f);
    std::cout << "sampled: ";
    print_ids(gpu_sampled);
#endif

    return 0;
}
