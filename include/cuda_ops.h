#pragma once

#include "cuda_tensor.h"

/**
 * @brief GELU (tanh approximation) on the GPU, in place.
 *
 * Overloads the CPU gelu(const Tensor&): same formula, but the data stays
 * in GPU memory and is overwritten (no extra allocation).
 * @param tensor GPU tensor of any shape; its values are replaced by gelu(x).
 */
__host__ void gelu(CudaTensor &tensor);

/**
 * @brief In-place residual add on the GPU: a[i] += b[i].
 * @param a GPU tensor, overwritten with a + b (the residual stream).
 * @param b GPU tensor with the same shape as a; read only.
 * @throws std::invalid_argument if the shapes differ.
 */
__host__ void residual(CudaTensor &a, const CudaTensor &b);

/**
 * @brief Softmax along the last dimension on the GPU, in place (one block per row).
 *
 * Same result as the CPU softmax(const Tensor&), but the data stays in GPU memory.
 * @param x GPU tensor; every row of length dim(last) is replaced by its softmax.
 */
__host__ void softmax(CudaTensor &x);

/**
 * @brief LayerNorm over the last dimension on the GPU (one block per row).
 * @param input [T, d] GPU tensor.
 * @param weight [d] gamma.
 * @param bias [d] beta.
 * @param epsilon added to the variance before sqrt.
 * @return new [T, d] GPU tensor; input is left unchanged (the residual stream still needs it).
 * @throws std::invalid_argument if weight or bias size != d.
 */
__host__ CudaTensor layernorm(
    const CudaTensor &input,
    const CudaTensor &weight,
    const CudaTensor &bias,
    const float epsilon = 1e-5f);

/**
 * @brief Fully connected layer on the GPU: out = input x weights + bias.
 *
 * Matrix multiply goes to cuBLAS; the bias is added by a small broadcast kernel.
 * Weights are [in, out] (GPT-2 Conv1D layout), same as the CPU linear.
 * @param input [M, K] GPU tensor (M = tokens).
 * @param weights [K, N] GPU tensor.
 * @param bias [N] GPU tensor, added to every row.
 * @return new [M, N] GPU tensor.
 * @throws std::invalid_argument if K or the bias size does not match.
 */
__host__ CudaTensor linear(
    const CudaTensor &input,
    const CudaTensor &weights,
    const CudaTensor &bias);

/**
 * @brief Token + position embedding on the GPU.
 *
 * Row t of the output = wte[ids[t]] + wpe[start_pos + t].
 * The ids must already be in GPU memory: the caller owns that buffer and
 * reuses it across calls, so no allocation happens per token.
 * @param d_ids device pointer to T token ids (each must be < wte.dim(0)).
 * @param T number of tokens.
 * @param wte [vocab, d] token embedding table.
 * @param wpe [context, d] position embedding table.
 * @param start_pos position of ids[0] (0 for prefill, cache length for decode).
 * @return new [T, d] GPU tensor.
 * @throws std::invalid_argument if the tables' widths differ or the positions exceed wpe.
 */
__host__ CudaTensor embedding(
    const int *d_ids,
    const int T,
    const CudaTensor &wte,
    const CudaTensor &wpe,
    const int start_pos = 0);

/**
 * @brief Split the c_attn output: returns Q, appends K and V to the caches at row len.
 *
 * Each qkv row is [ q | k | v ], d numbers each. Pure data movement, no math.
 * @param qkv [T, 3d] GPU tensor.
 * @param k_cache [context, d] GPU tensor; rows len .. len+T-1 are overwritten.
 * @param v_cache [context, d] GPU tensor; same rows.
 * @param len number of tokens already in the cache.
 * @return new [T, d] GPU tensor Q.
 * @throws std::invalid_argument on bad shapes or if len + T exceeds the cache.
 */
__host__ CudaTensor split_qkv(
    const CudaTensor &qkv,
    CudaTensor &k_cache,
    CudaTensor &v_cache,
    const int len);

/**
 * @brief Attention scores for all heads: Q_h x K_h^T / sqrt(head_dim), causal mask applied.
 *
 * One thread per score (naive GEMM style). Future positions get -inf,
 * so a following softmax turns them into 0.
 * @param q [T, d] queries of the new tokens (from split_qkv).
 * @param k_cache [context, d] keys; rows 0 .. len+T-1 must already be filled.
 * @param len tokens already in the cache before this call (0 for prefill).
 * @param n_head number of heads (12 for GPT-2 small); head_dim = d / n_head.
 * @return new [n_head, T, len + T] GPU tensor.
 * @throws std::invalid_argument if d % n_head != 0, widths differ, or len + T exceeds the cache.
 */
__host__ CudaTensor attn_scores(
    const CudaTensor &q,
    const CudaTensor &k_cache,
    const int len,
    const int n_head = 12);

/**
 * @brief Weighted sum of values for all heads: probs_h x V_h, heads concatenated.
 *
 * One thread per output number. Head h writes columns h*head_dim .. of the result,
 * so the output is already the [T, d] "merged heads" tensor that c_proj expects.
 * @param probs [n_head, T, L] attention weights (after softmax).
 * @param v_cache [context, d] values; rows 0 .. L-1 must be filled.
 * @return new [T, d] GPU tensor.
 * @throws std::invalid_argument if d % n_head != 0 or L exceeds the cache.
 */
__host__ CudaTensor attn_values(const CudaTensor &probs, const CudaTensor &v_cache);

/**
 * @brief Causal multi-head self-attention on the GPU, with KV cache (same as the CPU attention).
 *
 * c_attn -> split_qkv (K/V appended to the caches) -> scores + mask -> softmax
 * -> weighted sum of V -> c_proj. All intermediates stay in GPU memory.
 * The caller advances len by T afterwards (once per forward, not per layer).
 * @param input [T, d] output of ln_1.
 * @param attn_weight [d, 3d] c_attn weight.
 * @param attn_bias [3d] c_attn bias.
 * @param proj_weight [d, d] c_proj weight.
 * @param proj_bias [d] c_proj bias.
 * @param k_cache [context, d] this layer's key cache; rows len .. len+T-1 are written.
 * @param v_cache [context, d] this layer's value cache; same rows.
 * @param len tokens already in the cache (0 for prefill).
 * @param n_head number of heads (12 for GPT-2 small).
 * @return new [T, d] GPU tensor.
 */
__host__ CudaTensor attention(
    const CudaTensor &input,
    const CudaTensor &attn_weight,
    const CudaTensor &attn_bias,
    const CudaTensor &proj_weight,
    const CudaTensor &proj_bias,
    CudaTensor &k_cache,
    CudaTensor &v_cache,
    const int len,
    const int n_head = 12);

/**
 * @brief GPT-2 MLP on the GPU: linear -> gelu -> linear (same as the CPU mlp).
 * @param input [T, d] output of ln_2.
 * @param fc_weight [d, 4d], fc_bias [4d], proj_weight [4d, d], proj_bias [d].
 * @return new [T, d] GPU tensor.
 */
__host__ CudaTensor mlp(
    const CudaTensor &input,
    const CudaTensor &fc_weight,
    const CudaTensor &fc_bias,
    const CudaTensor &proj_weight,
    const CudaTensor &proj_bias);

/**
 * @brief Next-token logits from the last row of the hidden states (cuBLAS GEMV).
 *
 * Weight tying: the weight is wte itself, used as [vocab, d] without a transposed copy. No bias.
 * @param hidden [T, d] hidden states after ln_f.
 * @param wte [vocab, d] token embedding table.
 * @return new [1, vocab] GPU tensor.
 * @throws std::invalid_argument if the widths differ.
 */
__host__ CudaTensor lm_head(const CudaTensor &hidden, const CudaTensor &wte);

