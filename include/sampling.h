#pragma once

#include "tensor.h"

#include <random>

Tensor apply_temperature(const Tensor &logits, const float temperature = 1.0f);
Tensor apply_top_p(const Tensor &probs, const float p = 0.5);
Tensor apply_top_k(const Tensor &logits, const int k = 5);
int sample(const Tensor &probs, std::mt19937 &rng);

/**
 * @brief Pick the next token id from one row of logits.
 *
 * temperature == 0: greedy (argmax).
 * Otherwise: temperature -> top-k -> softmax -> top-p -> draw one.
 * Shared by the CPU and GPU generate loops (sampling always runs on the CPU).
 * @param logits [1, vocab_size] scores for the next token.
 * @param temperature 0 means greedy; > 0 divides logits before sampling.
 * @param top_k keep only the k highest-scoring tokens.
 * @param top_p keep the smallest set of tokens whose probabilities sum to >= p.
 * @param rng random generator, created once by the caller.
 * @return the chosen token id.
 */
int pick_next(const Tensor &logits, float temperature, int top_k, float top_p, std::mt19937 &rng);

