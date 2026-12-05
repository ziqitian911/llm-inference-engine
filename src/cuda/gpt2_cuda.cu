/**
 * @file gpt2_cuda.cu
 * @brief GPT-2 forward pass on the GPU: same structure as gpt2.cpp, built from cuda_ops.
 */

#include "gpt2_cuda.h"
#include "cuda_check.h"
#include "cuda_ops.h"
#include "sampling.h"

#include <stdexcept>

GPT2Cuda::GPT2Cuda(const std::unordered_map<std::string, Tensor> &weights)
    : d_ids_(nullptr, &cudaFree)
{
    // upload once: from now on the weights never cross PCIe again
    for (const auto &[name, tensor] : weights)
    {
        weights_.emplace(name, CudaTensor(tensor));
    }

    const CudaTensor &wpe = w("transformer.wpe.weight");
    const int d = wpe.dim(1);
    context_ = wpe.dim(0);
    vocab_ = w("transformer.wte.weight").dim(0);

    // count the blocks from the weight names (12 for GPT-2 small)
    n_layer_ = 0;
    while (weights_.count("transformer.h." + std::to_string(n_layer_) + ".ln_1.weight"))
    {
        n_layer_++;
    }

    // preallocate the whole KV cache: no allocation while generating
    k_cache_.reserve(n_layer_);
    v_cache_.reserve(n_layer_);
    for (int i = 0; i < n_layer_; i++)
    {
        k_cache_.emplace_back(std::vector<int>{context_, d});
        v_cache_.emplace_back(std::vector<int>{context_, d});
    }

    int *ids = nullptr;
    CUDA_CHECK(cudaMalloc(&ids, context_ * sizeof(int)));
    d_ids_.reset(ids);
}

const CudaTensor &GPT2Cuda::w(const std::string &name) const
{
    return weights_.at(name);
}

void GPT2Cuda::block(CudaTensor &x, const int layer)
{
    const std::string p = "transformer.h." + std::to_string(layer) + ".";

    // x += attention(ln_1(x))
    residual(x, attention(
                    layernorm(x, w(p + "ln_1.weight"), w(p + "ln_1.bias")),
                    w(p + "attn.c_attn.weight"),
                    w(p + "attn.c_attn.bias"),
                    w(p + "attn.c_proj.weight"),
                    w(p + "attn.c_proj.bias"),
                    k_cache_[layer],
                    v_cache_[layer],
                    len_));

    // x += mlp(ln_2(x))
    residual(x, mlp(
                    layernorm(x, w(p + "ln_2.weight"), w(p + "ln_2.bias")),
                    w(p + "mlp.c_fc.weight"),
                    w(p + "mlp.c_fc.bias"),
                    w(p + "mlp.c_proj.weight"),
                    w(p + "mlp.c_proj.bias")));
}

CudaTensor GPT2Cuda::forward(const std::vector<int> &ids)
{
    const int T = ids.size();

    // ids can't be range-checked once they are on the GPU, so check them here
    for (const int id : ids)
    {
        if (id < 0 || id >= vocab_)
        {
            throw std::out_of_range("GPT2Cuda::forward: token id out of range");
        }
    }
    // the only per-step upload: T ints into the reused buffer
    CUDA_CHECK(cudaMemcpy(d_ids_.get(), ids.data(), T * sizeof(int), cudaMemcpyHostToDevice));

    CudaTensor x = embedding(d_ids_.get(), T, w("transformer.wte.weight"), w("transformer.wpe.weight"), len_);

    for (int layer = 0; layer < n_layer_; layer++)
    {
        block(x, layer);
    }

    // every layer has written its K/V rows len_ .. len_+T-1: advance once, after all layers
    len_ += T;

    return layernorm(x, w("transformer.ln_f.weight"), w("transformer.ln_f.bias"));
}

std::vector<int> GPT2Cuda::generate(
    const std::vector<int> &ids,
    int n_tokens,
    float temperature,
    int top_k,
    float top_p)
{
    if (static_cast<int>(ids.size()) + n_tokens > context_)
    {
        throw std::invalid_argument("GPT2Cuda::generate: prompt length + n_tokens exceeds the context length");
    }

    len_ = 0; // new sequence: old cache rows are simply overwritten
    std::vector<int> out = ids;
    std::mt19937 rng(42); // same fixed seed as the CPU generate

    for (int i = 0; i < n_tokens; i++)
    {
        // step 0 = prefill (whole prompt), later steps = decode (last token only)
        const std::vector<int> input = (i == 0) ? out : std::vector<int>{out.back()};

        // logits are the only thing that comes back to the CPU (vocab floats, ~200 KB)
        const Tensor logits = lm_head(forward(input), w("transformer.wte.weight")).to_host();
        out.push_back(pick_next(logits, temperature, top_k, top_p, rng));
    }

    return out;
}
