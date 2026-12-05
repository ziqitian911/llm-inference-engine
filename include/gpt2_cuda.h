#pragma once

#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_tensor.h"
#include "tensor.h"

/**
 * @brief GPT-2 small running entirely on the GPU.
 *
 * Holds everything that must stay in GPU memory between tokens:
 *  - all weights, uploaded once in the constructor (~500 MB over PCIe, never again)
 *  - the KV cache, preallocated to the full context length
 *  - a small buffer for the token ids of each step
 * Only token ids go in (4 bytes each) and logits come out (vocab floats) per step;
 * sampling stays on the CPU, shared with the CPU path (pick_next).
 * This is a class, unlike the CPU forward(): the cache and weights are state.
 */
class GPT2Cuda
{
public:
    /**
     * @brief Upload every weight to the GPU and allocate the KV cache.
     * @param weights all model weights as loaded by load_model().
     */
    explicit GPT2Cuda(const std::unordered_map<std::string, Tensor> &weights);

    /**
     * @brief Same contract as the CPU generate(): prefill the prompt, then decode one token per step.
     * @param ids prompt token ids.
     * @param n_tokens number of new tokens.
     * @param temperature 0 = greedy; otherwise sampling (temperature / top-k / top-p).
     * @param top_k keep the k best tokens before sampling.
     * @param top_p nucleus threshold.
     * @return prompt ids followed by the generated ids.
     * @throws std::invalid_argument if prompt + n_tokens exceeds the context length.
     */
    std::vector<int> generate(
        const std::vector<int> &ids,
        int n_tokens = 20,
        float temperature = 0.0f,
        int top_k = 50,
        float top_p = 1.0f);

private:
    // run new tokens through embedding + 12 blocks + ln_f; advances len_ by ids.size()
    CudaTensor forward(const std::vector<int> &ids);

    // x += attention(ln_1(x)); x += mlp(ln_2(x)), all on the GPU
    void block(CudaTensor &x, int layer);

    // weight lookup by its PyTorch name
    const CudaTensor &w(const std::string &name) const;

    std::unordered_map<std::string, CudaTensor> weights_;
    std::vector<CudaTensor> k_cache_; // one [context, d] per layer
    std::vector<CudaTensor> v_cache_;
    std::unique_ptr<int, decltype(&cudaFree)> d_ids_; // [context] token ids on the GPU, reused every step
    int len_ = 0;                                     // tokens already in the cache
    int n_layer_;
    int context_;
    int vocab_;
};
