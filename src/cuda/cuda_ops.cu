#include "cuda_ops.h"
#include "cuda_tensor.h"
#include "cuda_check.h"
#include "cublas_handle.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

/**
 * @brief One thread per element: x[i] = gelu(x[i]).
 * @param data device pointer, read and overwritten in place.
 * @param n number of elements; extra threads in the last block do nothing.
 */
__global__ void gelu_kernel(float *data, const int n)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    const float k = std::sqrt(2.0f / std::numbers::pi_v<float>);

    if (i < n)
    {
        const float x = data[i];
        data[i] = 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
    }
}

/**
 * @brief One thread per element: a[i] += b[i].
 * @param a device pointer, read and overwritten in place.
 * @param b device pointer, read only.
 * @param n number of elements; extra threads in the last block do nothing.
 */
__global__ void residual_kernel(float *a, const float *b, const int n)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < n)
    {
        a[i] += b[i];
    }
}

// threads per block for layernorm; must be a power of 2 (tree reduction halves it)
constexpr int LN_THREADS = 256;

/**
 * @brief One block per row: normalize row blockIdx.x, then scale by w and shift by b.
 *
 * Threads stride over the row (coalesced), each keeps a partial sum in a register,
 * then the block combines the partials in shared memory with a tree reduction.
 * Done twice: once for the mean, once for the variance.
 * @param in [T, d] input, device pointer.
 * @param out [T, d] output, device pointer.
 * @param w [d] gamma, shared by all rows.
 * @param b [d] beta, shared by all rows.
 * @param d row length (768 for GPT-2 small).
 * @param epsilon added to var before sqrt.
 */
__global__ void layernorm_kernel(
    const float *in,
    float *out,
    const float *w,
    const float *b,
    const int d,
    const float epsilon)
{
    // this block handles row blockIdx.x; tid = my seat in the block
    __shared__ float partial[LN_THREADS]; // one slot per thread, visible to the whole block
    const int tid = threadIdx.x;

    // ---- 1. mean ----
    // each thread sums its own elements: tid, tid + 256, tid + 512, ...
    // (neighbouring threads read neighbouring addresses -> coalesced)
    // sum is a register: private to this thread, so no race
    float sum = 0.0f;
    for (int i = tid; i < d; i += blockDim.x)
    {
        sum += in[blockIdx.x * d + i];
    }

    // hand my partial sum in, then wait until every thread has done so
    partial[tid] = sum;
    __syncthreads();

    // tree reduction: each round the first half adds the second half,
    // 256 -> 128 -> ... -> 1, so the total ends up in partial[0] after log2(256) = 8 rounds.
    // in one round every active thread writes a different slot -> no lock needed
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            partial[tid] += partial[tid + stride];
        }
        // outside the if: every thread must reach it, or the block hangs.
        // next round reads what this round wrote, so wait for everyone
        __syncthreads();
    }

    const float mean = partial[0] / d;
    sum = 0.0f;
    // partial is reused below and partial[0] gets overwritten:
    // wait until every thread has read the mean first
    __syncthreads();

    // ---- 2. variance: same two steps, only what we add changes ----
    for (int i = tid; i < d; i += blockDim.x)
    {
        float x = in[blockIdx.x * d + i];
        sum += (x - mean) * (x - mean);
    }
    partial[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    // safe to read: the last round above already synced, and nobody writes partial again
    const float var = partial[0] / d;

    // computed once per thread, not once per element
    const float std_dev = std::sqrt(var + epsilon);

    // ---- 3. normalize, then scale and shift ----
    // same strided split; every output has exactly one writer, so no sync needed.
    // in / out are [T, d] -> index includes the row;
    // w / b are [d], shared by all rows -> index is the column i only
    for (int i = tid; i < d; i += blockDim.x)
    {
        float x = in[blockIdx.x * d + i];
        out[blockIdx.x * d + i] = ((x - mean) / std_dev) * w[i] + b[i];
    }
}

/**
 * @brief Row-wise softmax, in place. One block per row (same pattern as layernorm).
 *
 * Two block-wide reductions: first the row max (for numerical stability),
 * then the sum of exp(x - max); finally every element becomes exp(x - max) / sum.
 * @param data [rows, L] device pointer, overwritten with the result.
 * @param L row length (may be smaller than the block: idle threads still join the reductions).
 */
__global__ void softmax_kernel(float *data, const int L)
{
    __shared__ float partial[LN_THREADS];
    const int tid = threadIdx.x;
    float *row = data + blockIdx.x * L; // this block's row

    // ---- 1. row max ----
    // start from -INFINITY (identity of max): a thread with no element hands in
    // a value that never wins
    float m = -INFINITY;
    for (int i = tid; i < L; i += blockDim.x)
    {
        m = fmaxf(m, row[i]);
    }
    partial[tid] = m;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        }
        __syncthreads();
    }

    const float row_max = partial[0];
    // partial is reused below: wait until everyone has read partial[0]
    __syncthreads();

    // ---- 2. row sum of exp(x - max) ----
    // start from 0 (identity of +)
    float sum = 0.0f;
    for (int i = tid; i < L; i += blockDim.x)
    {
        sum += expf(row[i] - row_max);
    }
    partial[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    const float row_sum = partial[0];

    // ---- 3. write back ----
    // each thread only touches its own elements, so no sync needed
    for (int i = tid; i < L; i += blockDim.x)
    {
        row[i] = expf(row[i] - row_max) / row_sum;
    }
}

/**
 * @brief One thread per (row i, column j) of Q: moves q, k and v at that spot.
 *
 * Each qkv row is [ q (d) | k (d) | v (d) ]. q goes to row i of Q;
 * k and v are appended to the caches at row len + i (after the old tokens).
 * @param qkv [T, 3d] output of c_attn.
 * @param q [T, d] output.
 * @param k_cache [context, d] key cache, rows len .. len+T-1 are written.
 * @param v_cache [context, d] value cache, same rows.
 * @param T number of new tokens.
 * @param d model width (768).
 * @param len tokens already in the cache.
 */
__global__ void split_qkv_kernel(
    const float *qkv,
    float *q,
    float *k_cache,
    float *v_cache,
    const int T,
    const int d,
    const int len)
{
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid < T * d)
    {
        const int i = tid / d;
        const int j = tid % d;

        const int src = i * 3 * d + j;
        const int cache_dst = (len + i) * d + j;
        q[i * d + j] = qkv[src];
        k_cache[cache_dst] = qkv[src + d];
        v_cache[cache_dst] = qkv[src + 2 * d];
    }
}
/**
 * @brief One thread per score: out[head][i][j] = Q_h[i] . K_h[j] / sqrt(head_dim), or -inf if j is in the future.
 *
 * This is Q_h x K_h^T for all heads at once: each cell of a matrix multiply is
 * one dot product (same as the naive mtx_mul GEMM, inner length = head_dim).
 * Q and K are read in place: head h is columns h*head_dim .. h*head_dim+head_dim-1
 * of each 768-wide row, so no copy and no transpose are needed.
 * @param q [T, d] queries of the new tokens.
 * @param k_cache [context, d] keys; rows 0 .. L-1 are valid (old tokens + new ones).
 * @param out [n_head, T, L] output, L = len + T.
 * @param T number of new tokens (rows of each table).
 * @param L len + T (columns of each table).
 * @param d model width (768).
 * @param head_dim d / n_head (64).
 * @param len tokens already in the cache before this call.
 * @param total n_head * T * L; extra threads in the last block do nothing.
 */
__global__ void attn_scores_kernel(
    const float *q,
    const float *k_cache,
    float *out,
    const int T,
    const int L,
    const int d,
    const int head_dim,
    const int len,
    const int total)
{
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= total)
    {
        return;
    }

    // flat index -> (head, i, j), biggest unit first (like seconds -> h:m:s):
    // one table = T * L numbers, one row = L numbers
    const int head = tid / (T * L);
    const int i = (tid / L) % T;
    const int j = tid % L;

    // new token i sits at position len + i in the whole sequence;
    // it may look at positions 0 .. len + i, not later ones (causal mask)
    if (j > len + i)
    {
        out[tid] = -INFINITY; // exp(-inf) = 0 in softmax
        return;
    }

    // start of this head's 64 numbers in row i of Q and row j of K
    const float *q_row = q + i * d + head * head_dim;
    const float *k_row = k_cache + j * d + head * head_dim;

    float sum = 0.0f;
    for (int x = 0; x < head_dim; x++)
    {
        sum += q_row[x] * k_row[x];
    }

    // out is [n_head, T, L] row-major, so its flat index is exactly tid
    out[tid] = sum * rsqrtf(static_cast<float>(head_dim));
}

/**
 * @brief One thread per output number: out[i][c] = sum_j probs[head][i][j] * V[j][c], head = c / head_dim.
 *
 * This is probs_h x V_h for all heads at once, and the result is written straight
 * into the concatenated [T, d] layout (head h fills columns h*head_dim ..), so no
 * separate "merge heads" step is needed.
 * Neighbouring threads have neighbouring c, so they read neighbouring V addresses (coalesced).
 * @param probs [n_head, T, L] attention weights (softmax output; masked entries are 0).
 * @param v_cache [context, d] values; rows 0 .. L-1 are valid.
 * @param out [T, d] output.
 * @param T number of new tokens.
 * @param L len + T, tokens that can be attended to.
 * @param d model width (768).
 * @param head_dim d / n_head (64).
 */
__global__ void attn_values_kernel(
    const float *probs,
    const float *v_cache,
    float *out,
    const int T,
    const int L,
    const int d,
    const int head_dim)
{
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= T * d)
    {
        return;
    }

    // which output number am I: row i (new token), column c (0 .. 767)
    const int i = tid / d;
    const int c = tid % d;
    // column c belongs to this head (64 columns per head)
    const int head = c / head_dim;

    // row i of this head's weight table: L weights, one per token
    const float *p_row = probs + (head * T + i) * L;

    // weighted sum of column c over all L tokens' V rows
    float sum = 0.0f;
    for (int j = 0; j < L; j++)
    {
        sum += p_row[j] * v_cache[j * d + c];
    }

    // out is [T, d] row-major, so its flat index is exactly tid
    out[tid] = sum;
}

/**
 * @brief One thread per element: out[i] += bias[column of i] (broadcast over rows).
 * @param a [M, N] output, device pointer, updated in place.
 * @param b [N] bias, device pointer; every row reuses the same N values.
 * @param n total elements, M * N.
 * @param N row length; i % N is the column of element i.
 */
__global__ void add_bias_kernel(float *a, const float *b, const int n, const int N)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
    {
        a[i] += b[i % N];
    }
}

/**
 * @brief One thread per output element: out[t][j] = wte[ids[t]][j] + wpe[start_pos + t][j].
 *
 * The output is treated as one flat strip of T * d numbers; each thread
 * recovers its row (which token) with / and its column with %.
 * @param d_ids [T] token ids, device pointer.
 * @param wte [vocab, d] token embedding table.
 * @param wpe [context, d] position embedding table.
 * @param out [T, d] output.
 * @param start_pos position of the first token (0 for prefill, cache length for decode).
 */
__global__ void embedding_kernel(
    const int *d_ids,
    const float *wte,
    const float *wpe,
    float *out,
    const int T,
    const int d,
    const int start_pos)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < T * d)
    {
        const int row = tid / d;
        const int col = tid % d;
        out[tid] = wte[d_ids[row] * d + col] + wpe[(row + start_pos) * d + col];
    }
}

__host__ void gelu(CudaTensor &tensor)
{
    float *data = tensor.data();
    const int size = tensor.size();

    // 1D launch: enough 256-thread blocks to cover all elements (round up)
    const int threads = 256;
    const int blocks = (size + threads - 1) / threads;

    gelu_kernel<<<blocks, threads>>>(data, size);

    /*
    launch is asynchronous: this only catches launch errors (bad config etc.).
    no sync here; a later cudaMemcpy waits for the kernel automatically.
    */
    CUDA_CHECK(cudaGetLastError());
}

__host__ void softmax(CudaTensor &x)
{
    const int L = x.dim(x.shape().size() - 1); // last dim = row length
    const int rows = x.size() / L;

    softmax_kernel<<<rows, LN_THREADS>>>(x.data(), L);
    CUDA_CHECK(cudaGetLastError());
}

__host__ CudaTensor split_qkv(
    const CudaTensor &qkv,
    CudaTensor &k_cache,
    CudaTensor &v_cache,
    const int len)
{
    const int T = qkv.dim(0);
    const int d = qkv.dim(1) / 3;

    if (qkv.dim(1) != 3 * d || k_cache.dim(1) != d || v_cache.dim(1) != d)
    {
        throw std::invalid_argument("split_qkv: qkv must be [T, 3d] and caches [context, d]");
    }
    // new rows len .. len+T-1 must fit in the cache
    if (len < 0 || len + T > k_cache.dim(0) || len + T > v_cache.dim(0))
    {
        throw std::invalid_argument("split_qkv: cache is full");
    }

    CudaTensor q({T, d});

    const int threads = 256;
    const int blocks = (T * d + threads - 1) / threads;

    split_qkv_kernel<<<blocks, threads>>>(
        qkv.data(), q.data(), k_cache.data(), v_cache.data(), T, d, len);
    CUDA_CHECK(cudaGetLastError());
    return q;
}

__host__ CudaTensor attn_scores(
    const CudaTensor &q,
    const CudaTensor &k_cache,
    const int len,
    const int n_head)
{
    const int T = q.dim(0);
    const int d = q.dim(1);

    if (n_head <= 0 || d % n_head != 0)
    {
        throw std::invalid_argument("attn_scores: d must be divisible by n_head");
    }
    if (k_cache.dim(1) != d)
    {
        throw std::invalid_argument("attn_scores: q and k_cache must have the same width");
    }
    // the keys of rows 0 .. len+T-1 must already be in the cache (split_qkv wrote them)
    if (len < 0 || len + T > k_cache.dim(0))
    {
        throw std::invalid_argument("attn_scores: len + T exceeds the cache");
    }

    const int L = len + T;
    const int head_dim = d / n_head;

    CudaTensor out({n_head, T, L});

    const int total = out.size();
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;

    attn_scores_kernel<<<blocks, threads>>>(
        q.data(), k_cache.data(), out.data(), T, L, d, head_dim, len, total);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

__host__ CudaTensor attn_values(const CudaTensor &probs, const CudaTensor &v_cache)
{
    const int n_head = probs.dim(0);
    const int T = probs.dim(1);
    const int L = probs.dim(2);
    const int d = v_cache.dim(1);

    if (d % n_head != 0)
    {
        throw std::invalid_argument("attn_values: d must be divisible by n_head");
    }
    // the weights cover L tokens, so the cache must hold at least L rows
    if (L > v_cache.dim(0))
    {
        throw std::invalid_argument("attn_values: probs cover more tokens than the cache holds");
    }

    CudaTensor out({T, d});

    const int threads = 256;
    const int blocks = (T * d + threads - 1) / threads;

    attn_values_kernel<<<blocks, threads>>>(
        probs.data(), v_cache.data(), out.data(), T, L, d, d / n_head);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

__host__ void residual(CudaTensor &a, const CudaTensor &b)
{
    // check dimension
    if (a.shape() != b.shape())
    {
        throw std::invalid_argument("residual: shapes must match");
    }

    float *d_a = a.data();
    const float *d_b = b.data();
    const int size = a.size();

    const int threads = 256;
    const int blocks = (size + threads - 1) / threads;

    residual_kernel<<<blocks, threads>>>(d_a, d_b, size);

    CUDA_CHECK(cudaGetLastError());
}

__host__ CudaTensor layernorm(
    const CudaTensor &input,
    const CudaTensor &weight,
    const CudaTensor &bias,
    const float epsilon)
{
    const int T = input.dim(0);
    const int d = input.dim(1);

    if (weight.size() != d || bias.size() != d)
    {
        throw std::invalid_argument("layernorm: weight and bias must have size d");
    }

    CudaTensor out({T, d});

    // one block per row, LN_THREADS threads cooperate on that row
    layernorm_kernel<<<T, LN_THREADS>>>(
        input.data(), out.data(), weight.data(), bias.data(), d, epsilon);

    CUDA_CHECK(cudaGetLastError());

    return out;
}

__host__ CudaTensor linear(
    const CudaTensor &input,
    const CudaTensor &weights,
    const CudaTensor &bias)
{

    // check dim
    if (input.dim(1) != weights.dim(0))
    {
        throw std::invalid_argument("linear: input cols must equal weights rows");
    }

    const int M = input.dim(0);
    const int K = input.dim(1);
    const int N = weights.dim(1);

    if (bias.size() != N)
    {
        throw std::invalid_argument("linear: bias size must equal weights cols.");
    }

    CudaTensor out({M, N});

    const float alpha = 1.0f, beta = 0.0f; // out = 1 * (input x weights) + 0 * out

    /*
    cuBLAS is column-major: our row-major [R, C] buffer looks like its transpose [C, R].
    So we ask it for out^T = weights^T x input^T, which it already "sees" for free:
    weights goes first, input second, M and N swapped.
    Each leading dimension = row length of that matrix in our row-major view.
    */
    cublasSgemm(
        get_cublas_handle(),
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        weights.data(), N,
        input.data(), K,
        &beta,
        out.data(), N);

    // same default stream as cuBLAS, so this runs after the multiply has finished
    const int threads = 256;
    const int blocks = (out.size() + threads - 1) / threads;

    add_bias_kernel<<<blocks, threads>>>(out.data(), bias.data(), out.size(), N);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

__host__ CudaTensor embedding(const int *d_ids, const int T, const CudaTensor &wte, const CudaTensor &wpe, const int start_pos)
{

    const int d = wte.dim(1);

    // both tables must have the same row length, or the add is misaligned
    if (wpe.dim(1) != d)
    {
        throw std::invalid_argument("embedding: wte and wpe must have the same width");
    }

    // wpe has one row per position (1024 for GPT-2); reading past it is out of bounds
    if (start_pos < 0 || start_pos + T > wpe.dim(0))
    {
        throw std::invalid_argument("embedding: positions exceed the context length");
    }

    // token ids are already on the GPU, so their range can't be checked here;
    // the caller checks them before copying them over

    CudaTensor out({T, d});

    const int threads = 256;
    const int blocks = (out.size() + threads - 1) / threads;

    embedding_kernel<<<blocks, threads>>>(d_ids, wte.data(), wpe.data(), out.data(), T, d, start_pos);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

__host__ CudaTensor attention(
    const CudaTensor &input,
    const CudaTensor &attn_weight,
    const CudaTensor &attn_bias,
    const CudaTensor &proj_weight,
    const CudaTensor &proj_bias,
    CudaTensor &k_cache,
    CudaTensor &v_cache,
    const int len,
    const int n_head)
{
    // same 6 steps as the CPU attention, each one a GPU op;
    // every intermediate stays in GPU memory
    const CudaTensor qkv = linear(input, attn_weight, attn_bias); // [T, 3d]
    const CudaTensor q = split_qkv(qkv, k_cache, v_cache, len);   // [T, d], K/V appended at row len
    CudaTensor scores = attn_scores(q, k_cache, len, n_head);      // [n_head, T, len+T], future = -inf
    softmax(scores);                                               // each row -> weights summing to 1
    const CudaTensor y = attn_values(scores, v_cache);             // [T, d], heads already concatenated
    return linear(y, proj_weight, proj_bias);                      // [T, d]
}

__host__ CudaTensor mlp(
    const CudaTensor &input,
    const CudaTensor &fc_weight,
    const CudaTensor &fc_bias,
    const CudaTensor &proj_weight,
    const CudaTensor &proj_bias)
{
    CudaTensor hidden = linear(input, fc_weight, fc_bias); // [T, 4d]
    gelu(hidden);                                          // in place
    return linear(hidden, proj_weight, proj_bias);         // [T, d]
}

__host__ CudaTensor lm_head(const CudaTensor &hidden, const CudaTensor &wte)
{
    const int T = hidden.dim(0);
    const int d = hidden.dim(1);
    const int vocab = wte.dim(0);

    if (wte.dim(1) != d)
    {
        throw std::invalid_argument("lm_head: wte width must equal the hidden width");
    }

    CudaTensor logits({1, vocab});

    // only the last token's row predicts the next token; point at it, no copy
    const float *last = hidden.data() + (T - 1) * d;

    const float alpha = 1.0f, beta = 0.0f;

    /*
    GEMV: logits[v] = sum_k wte[v][k] * last[k], one dot product per vocab row.
    Row-major wte [vocab, d] looks to column-major cuBLAS like a [d, vocab] matrix
    (leading dimension d). Asking for its transpose (CUBLAS_OP_T) gives [vocab, d] x [d] = [vocab]:
    exactly "every row of wte dotted with last", with no transposed copy of wte (154 MB).
    */
    cublasSgemv(
        get_cublas_handle(),
        CUBLAS_OP_T,
        d, vocab,
        &alpha,
        wte.data(), d,
        last, 1,
        &beta,
        logits.data(), 1);

    CUDA_CHECK(cudaGetLastError());
    return logits;
}

