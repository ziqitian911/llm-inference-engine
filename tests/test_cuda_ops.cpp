#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cuda_check.h"
#include "cuda_ops.h"
#include "cuda_tensor.h"
#include "gpt2.h"
#include "ops.h"
#include "tensor.h"

/**
 * @brief GPU gelu (in place) must match the CPU gelu, which already matches PyTorch.
 *
 * 1000 elements: not a multiple of 256, so the last block has idle threads
 * (checks the i < n guard), and it needs 4 blocks (checks the index formula).
 */
TEST(CudaOps, GeluMatchesCpu)
{
    // inputs from -5 to 5: negatives, zero region, positives
    const int n = 1000;
    std::vector<float> values(n);
    for (int i = 0; i < n; i++)
    {
        values[i] = -5.0f + 10.0f * i / (n - 1);
    }
    Tensor cpu({1, n}, values);

    // reference answer: CPU version
    Tensor expected = gelu(cpu);

    // GPU version: upload, gelu in place, download
    CudaTensor gpu(cpu);
    gelu(gpu);
    Tensor actual = gpu.to_host();

    ASSERT_EQ(actual.shape(), expected.shape());

    // GPU tanh is not bit-identical to the CPU one, so allow a tiny error
    for (int i = 0; i < n; i++)
    {
        EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "mismatch at index " << i;
    }
}

/**
 * @brief GPU residual add (in place) must match the CPU operator+=.
 *
 * 1000 elements: not a multiple of 256, so the last block has idle threads
 * (checks the i < n guard), same as the gelu test.
 * a and b use different slopes so a + b is non-zero and varies per element:
 * a kernel that wrote 0, or only copied a or b, would fail.
 * Tolerance 1e-5: a single float add per element, so the results should be
 * (almost) bit-identical.
 */
TEST(CudaOps, ResidualMatchesCpu)
{
    const int n = 1000;
    std::vector<float> values_1(n);
    std::vector<float> values_2(n);
    for (int i = 0; i < n; i++)
    {
        values_1[i] = -5.0f + 10.0f * i / (n - 1); // -5 .. 5
        values_2[i] = 2.0f - 3.0f * i / (n - 1);   //  2 .. -1
    }
    Tensor cpu_1({1, n}, values_1);
    const Tensor cpu_2({1, n}, values_2);

    // upload before the CPU add, so the GPU starts from the original values
    CudaTensor gpu_1(cpu_1);
    const CudaTensor gpu_2(cpu_2);

    cpu_1 += cpu_2; // expected answer, computed on the CPU

    residual(gpu_1, gpu_2); // gpu_1 is overwritten in place

    Tensor actual = gpu_1.to_host();

    ASSERT_EQ(cpu_1.shape(), actual.shape());

    for (int i = 0; i < n; i++)
    {
        EXPECT_NEAR(actual[i], cpu_1[i], 1e-5f) << "mismatch at index " << i;
    }
}

/**
 * @brief GPU layernorm must match the CPU layernorm, which already matches PyTorch.
 *
 * Shape [4, 768] = GPT-2's "Hello, world!" case: 4 rows -> 4 blocks,
 * 768 = 3 x 256 so every thread strides 3 times.
 * w and b vary per column, so using the wrong index for them (e.g. tid
 * instead of the column) would show up past column 255.
 * Tolerance 1e-4: the GPU sums in a different order (tree) than the CPU
 * (left to right), so float rounding differs slightly.
 */
TEST(CudaOps, LayerNormMatchesCpu)
{
    const int T = 4;
    const int d = 768;

    std::vector<float> x(T * d);
    for (int i = 0; i < T * d; i++)
    {
        // deterministic, non-trivial values; each row has a different mean/scale
        x[i] = std::sin(0.01f * i) * (1.0f + i / d) + 0.1f * (i / d);
    }
    std::vector<float> wv(d);
    std::vector<float> bv(d);
    for (int j = 0; j < d; j++)
    {
        wv[j] = 0.5f + 0.001f * j;
        bv[j] = -0.2f + 0.0005f * j;
    }

    const Tensor cpu_x({T, d}, x);
    const Tensor cpu_w({d}, wv);
    const Tensor cpu_b({d}, bv);

    const Tensor expected = layernorm(cpu_x, cpu_w, cpu_b);

    const CudaTensor gpu_x(cpu_x);
    const CudaTensor gpu_w(cpu_w);
    const CudaTensor gpu_b(cpu_b);

    const Tensor actual = layernorm(gpu_x, gpu_w, gpu_b).to_host();

    ASSERT_EQ(expected.shape(), actual.shape());
    for (int i = 0; i < T * d; i++)
    {
        EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "mismatch at index " << i;
    }
}

/**
 * @brief Build a [rows, cols] CPU tensor with deterministic, non-repeating values.
 *
 * sin of a non-integer step never lines up with rows/cols, so a wrong stride
 * or swapped dimension gives clearly different numbers.
 */
static Tensor make_tensor(const int rows, const int cols, const float scale, const float phase)
{
    std::vector<float> v(rows * cols);
    for (int i = 0; i < rows * cols; i++)
    {
        v[i] = scale * std::sin(0.37f * i + phase);
    }
    return Tensor({rows, cols}, v);
}

/**
 * @brief Run GPU linear and CPU linear on the same data and compare every element.
 *
 * The CPU linear already matches PyTorch (GPT-2 logits), so it is the reference.
 * Tolerance 1e-3: each output is a dot product of K terms; cuBLAS adds them in
 * a different order (and with FMA), so float rounding differs a little more
 * than for layernorm. Outputs here are O(1), so 1e-3 still catches real bugs
 * (a wrong ld, a swapped M/N or a missing bias is off by far more).
 */
static void check_linear(const int M, const int K, const int N)
{
    const Tensor cpu_x = make_tensor(M, K, 1.0f, 0.0f);
    const Tensor cpu_w = make_tensor(K, N, 0.05f, 1.0f); // GPT-2-like small weights
    std::vector<float> bv(N);
    for (int j = 0; j < N; j++)
    {
        bv[j] = 0.5f - 0.001f * j; // different per column: catches a wrong bias index
    }
    const Tensor cpu_b({N}, bv);

    const Tensor expected = linear(cpu_x, cpu_w, cpu_b);

    const CudaTensor gpu_x(cpu_x);
    const CudaTensor gpu_w(cpu_w);
    const CudaTensor gpu_b(cpu_b);
    const Tensor actual = linear(gpu_x, gpu_w, gpu_b).to_host();

    ASSERT_EQ(expected.shape(), actual.shape());
    for (int i = 0; i < M * N; i++)
    {
        EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "mismatch at index " << i;
    }
}

/**
 * @brief Prefill shape of attn.c_attn: [4, 768] x [768, 2304].
 *
 * Non-square on purpose: with M != N != K, any mix-up of M/N/K or of the
 * leading dimensions in the cuBLAS call breaks the result (a square test
 * would hide it, as happened in M3).
 */
TEST(CudaOps, LinearMatchesCpuPrefill)
{
    check_linear(4, 768, 2304);
}

/**
 * @brief Decode shape of mlp.c_proj: [1, 3072] x [3072, 768].
 *
 * M = 1 is the GEMV case every decode step hits; K = 3072 is the longest
 * dot product in GPT-2.
 */
TEST(CudaOps, LinearMatchesCpuDecode)
{
    check_linear(1, 3072, 768);
}

/**
 * @brief Wrong shapes must throw before anything is launched.
 */
TEST(CudaOps, LinearRejectsBadShapes)
{
    const CudaTensor x(make_tensor(4, 768, 1.0f, 0.0f));
    const CudaTensor w(make_tensor(768, 2304, 1.0f, 0.0f));
    const CudaTensor bad_w(make_tensor(3072, 768, 1.0f, 0.0f));
    const CudaTensor b(Tensor({2304}, std::vector<float>(2304, 0.0f)));
    const CudaTensor bad_b(Tensor({3072}, std::vector<float>(3072, 0.0f)));

    EXPECT_THROW(linear(x, bad_w, b), std::invalid_argument); // K mismatch
    EXPECT_THROW(linear(x, w, bad_b), std::invalid_argument); // bias size != N
}

/**
 * @brief Copy token ids into a GPU buffer that frees itself (unique_ptr + cudaFree).
 *
 * In the engine this buffer is allocated once and reused; a test just needs one.
 */
static std::unique_ptr<int, decltype(&cudaFree)> upload_ids(const std::vector<int> &ids)
{
    int *raw = nullptr;
    CUDA_CHECK(cudaMalloc(&raw, ids.size() * sizeof(int)));
    std::unique_ptr<int, decltype(&cudaFree)> d_ids(raw, &cudaFree);
    CUDA_CHECK(cudaMemcpy(raw, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    return d_ids;
}

/**
 * @brief Run GPU and CPU embedding on the same small tables and compare.
 *
 * Small tables (vocab 50, context 16) keep the test fast; d = 768 is GPT-2's width.
 * Exact match (EXPECT_FLOAT_EQ, not a tolerance): each output is a single float add
 * of the same two numbers on CPU and GPU, so there is no rounding difference.
 */
static void check_embedding(const std::vector<int> &ids, const int start_pos)
{
    const int vocab = 50;
    const int context = 16;
    const int d = 768;

    std::vector<float> te(vocab * d);
    std::vector<float> pe(context * d);
    for (int i = 0; i < vocab * d; i++)
    {
        te[i] = std::sin(0.13f * i); // every row different: a wrong row index shows up
    }
    for (int i = 0; i < context * d; i++)
    {
        pe[i] = 0.1f * std::cos(0.29f * i);
    }
    const Tensor cpu_wte({vocab, d}, te);
    const Tensor cpu_wpe({context, d}, pe);

    const Tensor expected = embedding(ids, cpu_wte, cpu_wpe, start_pos);

    const CudaTensor gpu_wte(cpu_wte);
    const CudaTensor gpu_wpe(cpu_wpe);
    const auto d_ids = upload_ids(ids);
    const int T = static_cast<int>(ids.size());

    const Tensor actual = embedding(d_ids.get(), T, gpu_wte, gpu_wpe, start_pos).to_host();

    ASSERT_EQ(expected.shape(), actual.shape());
    for (int i = 0; i < T * d; i++)
    {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "mismatch at index " << i;
    }
}

/**
 * @brief Prefill: 5 tokens from position 0, ids out of order and repeated.
 */
TEST(CudaOps, EmbeddingMatchesCpuPrefill)
{
    check_embedding({7, 3, 42, 0, 7}, 0);
}

/**
 * @brief Decode: one token at position 9.
 *
 * start_pos != 0 is the point: passing 0 to the kernel instead of start_pos
 * would read wpe row 0 and fail here (prefill alone would not notice).
 */
TEST(CudaOps, EmbeddingMatchesCpuDecode)
{
    check_embedding({42}, 9);
}

/**
 * @brief Bad tables or positions past the context must throw before launching.
 */
TEST(CudaOps, EmbeddingRejectsBadInputs)
{
    const int d = 768;
    const CudaTensor wte(Tensor({50, d}, std::vector<float>(50 * d, 0.0f)));
    const CudaTensor wpe(Tensor({16, d}, std::vector<float>(16 * d, 0.0f)));
    const CudaTensor narrow_wpe(Tensor({16, 64}, std::vector<float>(16 * 64, 0.0f)));
    const auto d_ids = upload_ids({1, 2, 3, 4});

    EXPECT_THROW(embedding(d_ids.get(), 4, wte, narrow_wpe), std::invalid_argument); // widths differ
    EXPECT_THROW(embedding(d_ids.get(), 4, wte, wpe, 13), std::invalid_argument);    // 13 + 4 > 16
}

/**
 * Softmax: CPU softmax is the reference.
 * Two shapes:
 *  - [4, 768]: rows longer than the block (256), so each thread handles 3 elements;
 *    using data instead of this block's row would break rows 1..3.
 *  - [12, 5]: rows much shorter than the block (like decode scores), so 251 threads
 *    per block get no element; a wrong reduction start value (0 instead of -inf)
 *    would show up because some rows are all negative.
 * Also checks a row containing -inf (masked positions) becomes exactly 0.
 * Tolerance 1e-5: outputs are in [0, 1]; only the summation order differs.
 */
static void check_softmax(const int rows, const int L)
{
    std::vector<float> x(rows * L);
    for (int i = 0; i < rows * L; i++)
    {
        // includes all-negative rows and rows with large values (stability check)
        x[i] = 3.0f * std::sin(0.37f * i) - 0.5f * (i / L) + (i % 7 == 0 ? 20.0f : 0.0f);
    }

    const Tensor cpu_x({rows, L}, x);
    const Tensor expected = softmax(cpu_x);

    CudaTensor gpu_x(cpu_x);
    softmax(gpu_x);
    const Tensor actual = gpu_x.to_host();

    ASSERT_EQ(expected.shape(), actual.shape());
    for (int i = 0; i < rows * L; i++)
    {
        EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "mismatch at index " << i;
    }
}

TEST(CudaOps, SoftmaxMatchesCpuLongRows)
{
    check_softmax(4, 768);
}

TEST(CudaOps, SoftmaxMatchesCpuShortRows)
{
    check_softmax(12, 5);
}

TEST(CudaOps, SoftmaxMaskedEntriesBecomeZero)
{
    const float neg_inf = -std::numeric_limits<float>::infinity();
    // one causal-mask-like row: last two positions are in the future
    const Tensor cpu_x({1, 4}, {1.0f, 2.0f, neg_inf, neg_inf});

    CudaTensor gpu_x(cpu_x);
    softmax(gpu_x);
    const Tensor actual = gpu_x.to_host();

    // softmax of {1, 2} = {0.2689, 0.7311}
    EXPECT_NEAR(actual[0], 0.268941f, 1e-5f);
    EXPECT_NEAR(actual[1], 0.731059f, 1e-5f);
    EXPECT_EQ(actual[2], 0.0f);
    EXPECT_EQ(actual[3], 0.0f);
}

/**
 * split_qkv: pure data movement, so results must match EXACTLY (EXPECT_EQ, no tolerance).
 * Reference: built by hand on the CPU from the definition
 *   Q[i][j]             = qkv[i][j]
 *   k_cache[len + i][j] = qkv[i][d + j]
 *   v_cache[len + i][j] = qkv[i][2d + j]
 * Every qkv value is distinct (its own flat index), so reading the wrong
 * column or row would always show up.
 * The caches start filled with a sentinel (-7): rows outside len .. len+T-1
 * must still hold it afterwards, i.e. old tokens are never touched.
 *  - prefill: len = 0, T = 4
 *  - decode:  len = 4, T = 1 (writing to row 0 instead of row len is caught here)
 */
static void check_split_qkv(const int T, const int len)
{
    const int d = 768;
    const int context = 16;
    const float sentinel = -7.0f;

    std::vector<float> qkv_v(T * 3 * d);
    for (int i = 0; i < T * 3 * d; i++)
    {
        qkv_v[i] = static_cast<float>(i);
    }

    const CudaTensor qkv(Tensor({T, 3 * d}, qkv_v));
    const std::vector<float> filled(context * d, sentinel);
    CudaTensor k_cache(Tensor({context, d}, filled));
    CudaTensor v_cache(Tensor({context, d}, filled));

    const Tensor q = split_qkv(qkv, k_cache, v_cache, len).to_host();
    const Tensor k = k_cache.to_host();
    const Tensor v = v_cache.to_host();

    ASSERT_EQ(q.shape(), (std::vector<int>{T, d}));
    for (int i = 0; i < T; i++)
    {
        for (int j = 0; j < d; j++)
        {
            EXPECT_EQ(q[i * d + j], qkv_v[i * 3 * d + j]) << "Q mismatch at row " << i << " col " << j;
        }
    }

    for (int r = 0; r < context; r++)
    {
        const bool written = (r >= len && r < len + T);
        for (int j = 0; j < d; j++)
        {
            const float k_want = written ? qkv_v[(r - len) * 3 * d + d + j] : sentinel;
            const float v_want = written ? qkv_v[(r - len) * 3 * d + 2 * d + j] : sentinel;
            EXPECT_EQ(k[r * d + j], k_want) << "k_cache mismatch at row " << r << " col " << j;
            EXPECT_EQ(v[r * d + j], v_want) << "v_cache mismatch at row " << r << " col " << j;
        }
    }
}

TEST(CudaOps, SplitQkvPrefill)
{
    check_split_qkv(4, 0);
}

TEST(CudaOps, SplitQkvDecode)
{
    check_split_qkv(1, 4);
}

TEST(CudaOps, SplitQkvRejectsBadInputs)
{
    const int d = 8;
    const CudaTensor qkv({2, 3 * d});
    CudaTensor k_cache({4, d});
    CudaTensor v_cache({4, d});

    EXPECT_THROW(split_qkv(qkv, k_cache, v_cache, 3), std::invalid_argument); // 3 + 2 > 4 rows

    CudaTensor narrow_cache({4, d - 1});
    EXPECT_THROW(split_qkv(qkv, narrow_cache, v_cache, 0), std::invalid_argument); // width != d

    const CudaTensor bad_qkv({2, 3 * d + 1});
    EXPECT_THROW(split_qkv(bad_qkv, k_cache, v_cache, 0), std::invalid_argument); // not a multiple of 3
}

/**
 * attn_scores: reference built on the CPU straight from the definition
 *   scores[h][i][j] = sum_x Q[i][h*64 + x] * K[j][h*64 + x] / sqrt(64)   if j <= len + i
 *                   = -inf                                                otherwise
 * computed in double, so the only error is the GPU's float rounding.
 * Real GPT-2 sizes (d = 768, 12 heads) so the head offsets are the real ones.
 * Values follow a sin pattern: every cell differs and signs mix,
 * so a wrong head / row / column offset changes the result.
 * Tolerance 1e-4: 64 float products summed in a different order than the CPU.
 *  - prefill: len = 0, T = 4 -> [12, 4, 4], upper triangle masked
 *  - decode:  len = 4, T = 1 -> [12, 1, 5], nothing masked (the new token sees all)
 *  - mixed:   len = 2, T = 3 -> [12, 3, 5], mask must use len + i, not i
 */
static void check_attn_scores(const int T, const int len)
{
    const int d = 768;
    const int n_head = 12;
    const int head_dim = d / n_head;
    const int context = 16;
    const int L = len + T;

    std::vector<float> q_v(T * d);
    for (int i = 0; i < T * d; i++)
    {
        q_v[i] = std::sin(0.37f * i);
    }
    std::vector<float> k_v(context * d);
    for (int i = 0; i < context * d; i++)
    {
        k_v[i] = std::cos(0.11f * i);
    }

    const CudaTensor q(Tensor({T, d}, q_v));
    const CudaTensor k_cache(Tensor({context, d}, k_v));

    const Tensor s = attn_scores(q, k_cache, len, n_head).to_host();
    ASSERT_EQ(s.shape(), (std::vector<int>{n_head, T, L}));

    for (int h = 0; h < n_head; h++)
    {
        for (int i = 0; i < T; i++)
        {
            for (int j = 0; j < L; j++)
            {
                const float got = s[(h * T + i) * L + j];
                if (j > len + i)
                {
                    EXPECT_TRUE(std::isinf(got) && got < 0)
                        << "expected -inf at head " << h << " row " << i << " col " << j;
                    continue;
                }
                double want = 0.0;
                for (int x = 0; x < head_dim; x++)
                {
                    want += static_cast<double>(q_v[i * d + h * head_dim + x]) *
                            k_v[j * d + h * head_dim + x];
                }
                want /= std::sqrt(static_cast<double>(head_dim));
                EXPECT_NEAR(got, want, 1e-4) << "mismatch at head " << h << " row " << i << " col " << j;
            }
        }
    }
}

TEST(CudaOps, AttnScoresPrefill)
{
    check_attn_scores(4, 0);
}

TEST(CudaOps, AttnScoresDecode)
{
    check_attn_scores(1, 4);
}

TEST(CudaOps, AttnScoresMixed)
{
    check_attn_scores(3, 2);
}

TEST(CudaOps, AttnScoresRejectsBadInputs)
{
    const CudaTensor q({2, 24});
    const CudaTensor k_cache({4, 24});

    EXPECT_THROW(attn_scores(q, k_cache, 3, 12), std::invalid_argument); // 3 + 2 > 4 rows
    EXPECT_THROW(attn_scores(q, k_cache, 0, 5), std::invalid_argument);  // 24 % 5 != 0

    const CudaTensor narrow_cache({4, 23});
    EXPECT_THROW(attn_scores(q, narrow_cache, 0, 12), std::invalid_argument); // width != d
}

/**
 * attn_values: reference built on the CPU straight from the definition
 *   out[i][h*64 + x] = sum_j probs[h][i][j] * V[j][h*64 + x]
 * computed in double. Real GPT-2 sizes (d = 768, 12 heads).
 * probs are arbitrary (not normalized): the kernel is just a weighted sum,
 * and distinct values per head / row / column catch any wrong offset.
 * Cache rows from L on are filled with NaN: if the kernel read past the
 * valid tokens, NaN would spread into the result and the test would fail.
 * Tolerance 1e-4: up to L float products summed in a different order.
 *  - prefill: T = 4, L = 4
 *  - decode:  T = 1, L = 5
 *  - mixed:   T = 3, L = 5
 */
static void check_attn_values(const int T, const int L)
{
    const int d = 768;
    const int n_head = 12;
    const int head_dim = d / n_head;
    const int context = 16;

    std::vector<float> p_v(n_head * T * L);
    for (int i = 0; i < n_head * T * L; i++)
    {
        p_v[i] = std::sin(0.53f * i);
    }
    std::vector<float> v_v(context * d, std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < L * d; i++)
    {
        v_v[i] = std::cos(0.07f * i);
    }

    const CudaTensor probs(Tensor({n_head, T, L}, p_v));
    const CudaTensor v_cache(Tensor({context, d}, v_v));

    const Tensor out = attn_values(probs, v_cache).to_host();
    ASSERT_EQ(out.shape(), (std::vector<int>{T, d}));

    for (int i = 0; i < T; i++)
    {
        for (int c = 0; c < d; c++)
        {
            const int h = c / head_dim;
            double want = 0.0;
            for (int j = 0; j < L; j++)
            {
                want += static_cast<double>(p_v[(h * T + i) * L + j]) * v_v[j * d + c];
            }
            EXPECT_NEAR(out[i * d + c], want, 1e-4) << "mismatch at row " << i << " col " << c;
        }
    }
}

TEST(CudaOps, AttnValuesPrefill)
{
    check_attn_values(4, 4);
}

TEST(CudaOps, AttnValuesDecode)
{
    check_attn_values(1, 5);
}

TEST(CudaOps, AttnValuesMixed)
{
    check_attn_values(3, 5);
}

TEST(CudaOps, AttnValuesRejectsBadInputs)
{
    const CudaTensor probs({12, 2, 5});

    const CudaTensor short_cache({4, 24});
    EXPECT_THROW(attn_values(probs, short_cache), std::invalid_argument); // L = 5 > 4 rows

    const CudaTensor odd_cache({8, 25});
    EXPECT_THROW(attn_values(probs, odd_cache), std::invalid_argument); // 25 % 12 != 0
}

/**
 * Full GPU attention vs the CPU attention (which already matches PyTorch).
 * Same weights, same input, same starting caches on both sides; then:
 *   1. prefill: 4 tokens, len = 0
 *   2. decode:  1 more token, len = 4, reading the 4 cached K/V rows
 * Outputs AND caches must agree after each call, so the GPU caches are
 * proven to hold the right K/V for later steps.
 * Weights ~0.02 in size like real GPT-2 weights, so softmax is not saturated
 * and the weighting really matters. Tolerance 1e-4: several float reductions
 * (two GEMMs, dot products, softmax) summed in different orders.
 */
static Tensor pattern(const std::vector<int> &shape, const float freq, const float scale)
{
    int n = 1;
    for (const int s : shape)
    {
        n *= s;
    }
    std::vector<float> v(n);
    for (int i = 0; i < n; i++)
    {
        v[i] = scale * std::sin(freq * i);
    }
    return Tensor(shape, v);
}

TEST(CudaOps, AttentionMatchesCpuPrefillThenDecode)
{
    const int d = 768;
    const int context = 16;

    const Tensor attn_w = pattern({d, 3 * d}, 0.013f, 0.02f);
    const Tensor attn_b = pattern({3 * d}, 0.31f, 0.02f);
    const Tensor proj_w = pattern({d, d}, 0.017f, 0.02f);
    const Tensor proj_b = pattern({d}, 0.29f, 0.02f);

    const CudaTensor g_attn_w(attn_w), g_attn_b(attn_b), g_proj_w(proj_w), g_proj_b(proj_b);

    Tensor k_cpu({context, d}), v_cpu({context, d});
    CudaTensor k_gpu({context, d}), v_gpu({context, d});

    const auto check = [&](const Tensor &x, const int len)
    {
        const Tensor want = attention(x, attn_w, attn_b, proj_w, proj_b, k_cpu, v_cpu, len);
        const Tensor got = attention(CudaTensor(x), g_attn_w, g_attn_b, g_proj_w, g_proj_b,
                                     k_gpu, v_gpu, len).to_host();
        ASSERT_EQ(got.shape(), want.shape());
        for (int i = 0; i < want.size(); i++)
        {
            EXPECT_NEAR(got[i], want[i], 1e-4f) << "output mismatch at " << i << " (len " << len << ")";
        }

        // the rows written so far must match too; later steps depend on them
        const int filled = (len + x.dim(0)) * d;
        const Tensor k = k_gpu.to_host();
        const Tensor v = v_gpu.to_host();
        for (int i = 0; i < filled; i++)
        {
            EXPECT_NEAR(k[i], k_cpu[i], 1e-4f) << "k_cache mismatch at " << i;
            EXPECT_NEAR(v[i], v_cpu[i], 1e-4f) << "v_cache mismatch at " << i;
        }
    };

    check(pattern({4, d}, 0.05f, 1.0f), 0); // prefill
    check(pattern({1, d}, 0.07f, 1.0f), 4); // decode
}

/**
 * GPU mlp vs CPU mlp (already matches PyTorch): real GPT-2 sizes,
 * prefill-shaped input [4, 768] through [768, 3072] and back.
 * Tolerance 1e-4: two GEMMs with different summation order.
 */
TEST(CudaOps, MlpMatchesCpu)
{
    const int d = 768;
    const Tensor x = pattern({4, d}, 0.05f, 1.0f);
    const Tensor fc_w = pattern({d, 4 * d}, 0.011f, 0.02f);
    const Tensor fc_b = pattern({4 * d}, 0.23f, 0.02f);
    const Tensor proj_w = pattern({4 * d, d}, 0.019f, 0.02f);
    const Tensor proj_b = pattern({d}, 0.37f, 0.02f);

    const Tensor want = mlp(x, fc_w, fc_b, proj_w, proj_b);
    const Tensor got = mlp(CudaTensor(x), CudaTensor(fc_w), CudaTensor(fc_b),
                           CudaTensor(proj_w), CudaTensor(proj_b)).to_host();

    ASSERT_EQ(got.shape(), want.shape());
    for (int i = 0; i < want.size(); i++)
    {
        EXPECT_NEAR(got[i], want[i], 1e-4f) << "mismatch at " << i;
    }
}

/**
 * GPU lm_head vs CPU lm_head: only the LAST row of hidden may be used,
 * so rows 0 .. T-2 are filled with NaN: touching them would poison the result.
 * Vocab 1000 (not a multiple of anything special) keeps the test fast.
 * Tolerance 1e-4: 768-long dot products, different summation order.
 */
TEST(CudaOps, LmHeadMatchesCpuAndUsesLastRow)
{
    const int d = 768;
    const int T = 3;
    const int vocab = 1000;

    std::vector<float> h(T * d, std::numeric_limits<float>::quiet_NaN());
    for (int k = 0; k < d; k++)
    {
        h[(T - 1) * d + k] = std::sin(0.05f * k);
    }
    const Tensor hidden({T, d}, h);
    const Tensor wte = pattern({vocab, d}, 0.013f, 0.1f);

    const Tensor want = lm_head(hidden, wte);
    const Tensor got = lm_head(CudaTensor(hidden), CudaTensor(wte)).to_host();

    ASSERT_EQ(got.shape(), (std::vector<int>{1, vocab}));
    for (int v = 0; v < vocab; v++)
    {
        EXPECT_NEAR(got[v], want[v], 1e-4f) << "mismatch at vocab " << v;
    }
}

