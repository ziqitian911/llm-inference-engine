# llm-inference-engine

An inference engine **written from scratch in C++20 and CUDA**, with no deep-learning libraries. It started as an MNIST MLP and grew into **GPT-2 small (124M) text generation on the CPU and the GPU**, with a KV cache, greedy decoding and top-k / top-p sampling. Every step is checked against PyTorch and measured:

| | CPU (Apple M4 Pro) | GPU (RTX 5070 Ti Laptop) |
|:---|---:|---:|
| GPT-2 small, 20 new tokens | 8.3 &rarr; **103 tokens/s** (~12&times;) | **~510 tokens/s** (~14&times; the CPU on the same machine) |
| KV cache vs recomputing everything | **7.7&times;** at 20 tokens, **30.5&times;** at 100, **367&times;** per step at 1024 | |
| Square GEMM, N=2048 | 1.8 &rarr; **312 GFLOPS** (~170&times;) | hand-written kernel at ~14% of cuBLAS |

Greedy output matches PyTorch token for token on both backends.

## From MNIST MLP to GPT-2

```
token ids ─▶ embedding (wte + wpe) ─▶ 12 × block ─▶ ln_f ─▶ lm_head (tied to wte) ─▶ logits ─▶ pick next token
                                        │
                     x += attention(layernorm(x))     causal, 12 heads, KV cache
                     x += mlp(layernorm(x))           linear → GELU → linear
```

Every part was written and checked against PyTorch one at a time: embedding, LayerNorm, GELU, MLP, causal multi-head attention, then the 12 blocks, `ln_f` and `lm_head` (logits match), then generation. Tokenization stays in Python; the engine only sees token ids.

- **Weights**: `python/export_gpt2.py` writes all 148 tensors into one file (`[count]`, then per tensor `[name_len][name][ndim][dims][float32 data]`). `loader.*` reads it into a name &rarr; `Tensor` map. GPT-2's `Conv1D` already stores weights as `[in, out]`, so nothing is transposed.
- **KV cache**: keys and values of past tokens are preallocated per layer (`[1024, 768]`). Prefill runs the whole prompt once; each decode step runs only the newest token, whose query attends to all cached keys (`scores` is `[T, len + T]`, masked where `j > len + i`).
- **Sampling**: temperature &rarr; top-k &rarr; softmax &rarr; top-p &rarr; draw, with a fixed seed. `temperature = 0` means greedy; `top_k = 1` must equal greedy, which `main` checks.

### CPU: 8.3 &rarr; 103 tokens/s (Apple M4 Pro)

"Hello, world!" + 20 greedy tokens, Release build.

| Step | Time | tokens/s |
|:---|---:|---:|
| No KV cache (recompute the whole sequence every step) | 2.41 s | 8.3 |
| KV cache | 1.02 s | 19.5 |
| Move `Tensor::operator[]` into the header so it can inline | 0.44 s | 45.8 |
| `lm_head`: 8 independent accumulators | 0.19 s | 103 |

- **At first the KV cache gave only 2.3&times;.** Timing each part showed why: `lm_head` (`[1, 768] × [768, 50257]`, reading all 154 MB of `wte` every token) was ~44 ms per step, ~85% of the total. Amdahl's law.
- **An out-of-line `operator[]` blocked vectorization.** `-Rpass-missed` showed the loop could not be vectorized because the call was defined in another `.cpp`. Moving it into the class: `lm_head` 44 &rarr; 15 ms per step.
- **Vectorized multiplies, serial adds.** The assembly then showed `fmul.4s` but 16 serial `fadd` instructions: floating-point addition is not associative, so the compiler must keep one `sum += ...` chain in order. Splitting it into independent accumulators: 1 &rarr; 4 &rarr; 8 sums = 15.4 &rarr; 6.8 &rarr; 3.65 ms; 16 sums was slower (4.1 ms). Letting the compiler reorder (`#pragma clang fp reassociate(on)`) reached 2.0 ms. I kept the hand-written version because it does not depend on a Clang-only pragma.

#### Measured with the benchmark suite

`bench_roofline`, `bench_gemm` and `bench_kvcache` write CSVs (with machine, commit, build type and power source in every row) to `bench/results/`; `python/plot_bench.py` turns them into plots and [`bench/REPORT.md`](bench/REPORT.md). Medians with p10&ndash;p90, variants interleaved, a drift check before and after, and every result checked for correctness. Highlights on the M4 Pro (current code, so the no-cache baseline already includes the optimizations above):

- **KV cache, end to end:** 20 tokens 1.56 &rarr; 0.20 s (**7.7&times;**), 100 tokens 30.9 &rarr; 1.01 s (**30.5&times;**). The gap grows with length, as it should.
- **Cost per step matches the theory.** Fitting the single-step latency over L = 8&hellip;1024: no cache t(L) &asymp; 10.8 + 5.34&middot;L + 0.0019&middot;L&sup2; ms (quadratic, R&sup2; = 1.000), KV cache t(L) &asymp; 9.1 + 0.011&middot;L ms (linear, R&sup2; = 0.990). At L = 1024 one step is 7.46 s vs 20.3 ms (**367&times;**). Summing the KV-cache model over a full 1020-token generation predicts 14.85 s; measured: 14.38 s (+3.3 %).
- **Decode is memory-bound.** The measured single-thread read bandwidth is ~102 GB/s. At T = 1, the GPT-2 linear layers reach ~60&ndash;68 GB/s (60&ndash;67 % of it), and `lm_head` ~40&ndash;48 GB/s. Multithreading the row-split GEMM does not help at T = 1 (see below).

![KV cache: single-step latency vs context length](bench/plots/kv_step_latency.png)

### GPU: ~510 tokens/s (RTX 5070 Ti Laptop)

Same prompt and output, compared with the CPU path on the same laptop (Intel Core Ultra 9 275HX):

| Backend | Time (20 tokens) | tokens/s |
|:---|---:|---:|
| CPU | ~0.57 s | ~35 |
| GPU | ~0.039 s | ~510 |

*GPU time is the second run; the 0.33 s weight upload and one-time setup are not counted.*

- **Weights stay on the GPU.** `GPT2Cuda` uploads the weights once (~500 MB). Per step, only the token ids go in (4 bytes each) and the logits come out (~200 KB); the KV cache, hidden states and all intermediates never leave the GPU. Sampling runs on the CPU and is shared with the CPU path.
- **What runs where.** GEMMs (`c_attn`, `c_proj`, MLP) and `lm_head` (a GEMV on `wte`, with no transposed copy) use cuBLAS. Everything else is a hand-written kernel: embedding, bias add, GELU, residual add, LayerNorm and softmax (one block per row with a shared-memory tree reduction), splitting Q/K/V into the cache, attention scores with the causal mask, and the weighted sum of V (written straight into the concatenated-heads layout).
- **`CudaTensor`** owns device memory through `unique_ptr<float, cudaFree>` (Rule of Zero, move-only), next to the CPU `Tensor`, which manages a raw buffer by hand (Rule of Five) on purpose.
- **Checked against the CPU, piece by piece.** Each GPU op has a GoogleTest comparing it with the CPU version (which matches PyTorch), including prefill and decode shapes, sentinel values (NaN or a marker) in rows a kernel must not touch, and bad-shape errors. `compute-sanitizer memcheck` reports 0 errors.

## GEMM optimization (milestones 2 and 3)

Square N&times;N `float32` matrix multiply, GFLOPS = 2N&sup3; / time (higher is better).

### CPU — Apple M4 Pro, Release (`-O3`)

| Version | N=512 | N=1024 | N=2048 | Speedup @2048 |
|:---|---:|---:|---:|---:|
| Naive | 3.1 | 2.6 | 1.8 | 1&times; |
| Reorder + SIMD (NEON) | 33 | 35 | 33 | ~18&times; |
| Threaded | 159 | 248 | 312 | ~170&times; |
| Thread pool | 158 | 258 | 293 | ~160&times; |

### GPU — NVIDIA RTX 5070 Ti Laptop, kernel only

| Version | N=512 | N=1024 | N=2048 | % of cuBLAS @2048 |
|:---|---:|---:|---:|---:|
| Naive | 1587 | 1923 | 1911 | ~10% |
| Shared-memory tiled | 2136 | 2593 | 2625 | ~14% |
| cuBLAS | 9300 | 16677 | 18917 | 100% |

*Each number: one warm-up run, then the minimum of 5 timed runs. Every result is checked against the naive output. CPU rows time a whole `matmul()` call, including output allocation; GPU rows time the kernel only (cudaEvent), without host&harr;device copies. CPU and GPU were measured on different machines, so compare within a table, not across. See `src/bench.cpp`.*

### Key findings

**CPU**

- **Abstractions have hidden costs.** An indexing helper that heap-allocated on every element access made a 512&sup3; matmul take 33 s; flat indexing brought it to 0.37 s (~100&times;).
- **One keyword unlocked SIMD.** After reordering the loops (`ijk` &rarr; `ikj`) for sequential memory access, adding `__restrict__` told the compiler the matrices don't overlap, so it auto-vectorized the inner loop with NEON (confirmed with `-Rpass=loop-vectorize`): ~1.1 &rarr; ~32 GFLOPS.
- **Same optimization, opposite result.** Cache blocking was slower than plain reordering on the M4 Pro (27 vs. 33 GFLOPS at N=2048, 16 MB L2), but ~30% faster on an Intel Core Ultra 9 275HX. Optimizations are hardware-specific; measure on the target.
- **A thread pool isn't automatically faster.** On the M4 Pro, a persistent pool and spawning threads per call tie at every size. On the Intel machine the pool was ~1.9&times; faster at N=512, likely because thread startup is a large share of a ~1 ms job.
- **Decode is a different shape.** For `lm_head` with one token (`[1, 768] × [768, 50257]`), multithreading by rows left 13 of 14 threads idle and was slower than one thread: a single-row GEMM (GEMV) has to be split by columns, and it is limited by memory bandwidth, not compute (`src/bench_gemm.cpp`, part 2).

**GPU**

- **Aliasing, again.** Accumulating directly into the output array (`c[...] +=`) forced a global-memory write every iteration; accumulating in a local variable and writing once made the GPU matmul ~2.4&times; faster (end-to-end, N=2048). The compiler can't keep `c[...]` in a register because it can't prove the pointers don't alias: the same lesson as `__restrict__` on the CPU.
- **Shared-memory tiling: 1.4&times;, not 16&times;.** Tiling cuts global-memory reads by 16&times; in theory, but the kernel only got ~1.4&times; faster. I suspect the L1/L2 caches already absorbed much of that reuse in the naive kernel, and the bottleneck moved to shared memory (not yet verified with Nsight Compute).
- **cuBLAS is ~7&times; faster than my best kernel.** The main gap is register tiling (each thread computes many outputs), plus vectorized loads, double buffering, and avoiding shared-memory bank conflicts.
- **The kernel is not the whole story.** At N=2048, cuBLAS's kernel is ~7&times; faster than mine, but end-to-end only ~2&times;: host&harr;device copies take ~5 ms of its ~6 ms total. This is why the GPT-2 path keeps the weights resident on the GPU.

## Quick start

Requires a C++20 compiler and CMake &ge; 3.20. CUDA is optional: the GPU backend is built automatically when a CUDA compiler is found (`-DENABLE_CUDA=OFF` forces a CPU-only build).

```bash
# 1) export GPT-2 small weights (one-time; needs Python, PyTorch and transformers)
pip install torch transformers numpy
python python/export_gpt2.py     # writes model/gpt2.bin (~500 MB)

# 2) build and run (from the repository root)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/main                     # CPU (and GPU, if built) generation + checks against PyTorch
./build/bench                    # square GEMM benchmark (milestone 2)
./build/bench_roofline           # machine ceilings: memory bandwidth and peak FLOPS
./build/bench_gemm               # GEMM on square and GPT-2 shapes, T = 1 ... 512
./build/bench_kvcache            # KV cache vs no cache (add --quick for a short run)
python python/plot_bench.py      # plots + bench/REPORT.md from the newest CSVs (needs matplotlib)

# 3) unit tests (GPU ops vs the CPU reference; CUDA builds only)
ctest --test-dir build --output-on-failure
```

`main` prints token ids. To read them as text:

```bash
python -c "from transformers import GPT2TokenizerFast as T; print(T.from_pretrained('gpt2').decode([15496, 11, 995, 0, 775, 423]))"
```

With temperature 0.8, top-k 50 and top-p 0.9, "Hello, world!" continues as *"We have just finished up a few more days of work on our "Final Fantasy XV" and ..."*.

The original MNIST MLP (milestone 1: `python/export.py`, prediction `7`, same as PyTorch) is still in the history: `src/main.cpp` at commit `0bd14fa` is the last version that runs it.

## Code map

| Path | What |
|:---|:---|
| `include/tensor.h`, `src/tensor.cpp` | `Tensor`: N-dimensional array over a raw heap buffer, row-major strides, RAII + Rule of Five |
| `src/ops.cpp` | CPU operators: linear, ReLU, softmax, embedding, LayerNorm, GELU, MLP, attention with KV cache |
| `src/gpt2.cpp` | CPU GPT-2: blocks, forward, `lm_head`, generate |
| `src/sampling.cpp` | temperature, top-k, top-p, sampling |
| `src/gemm.cpp`, `src/threadpool.cpp` | GEMM modes (naive / reorder / blocked / threaded / thread pool) and the hand-written thread pool |
| `src/cuda/cuda_tensor.cu` | `CudaTensor`: device memory, upload / download |
| `src/cuda/cuda_ops.cu` | GPU operators (kernels + cuBLAS) |
| `src/cuda/gpt2_cuda.cu` | `GPT2Cuda`: weights resident on the GPU, KV cache, forward, generate |
| `src/cuda/gemm.cu` | CUDA GEMM kernels for the benchmark (naive, tiled, cuBLAS) |
| `src/bench_*.cpp`, `include/bench_common.h` | Benchmarks (roofline, GEMM, KV cache) writing CSVs to `bench/results/` |
| `python/plot_bench.py`, `bench/` | Plots and the generated benchmark report |
| `tests/` | GoogleTest unit tests |

## Limitations and future work

- **Attention kernels are naive.** One thread per score and per output value: each query row is re-read for every key. A FlashAttention-style kernel (tiling Q/K/V in shared memory and fusing scores, softmax and the weighted sum) is the natural next step.
- **GPU intermediates are allocated per op.** Every op `cudaMalloc`s its output; a real engine reuses buffers or uses a caching allocator.
- **`float32` only.** No int8 / int4 weight quantization yet.
- **One sequence at a time.** No batching, paged KV cache or scheduling (vLLM-style continuous batching).
- No EOS stop; generation is limited to the 1024-token context.
- The tiled CUDA GEMM kernel assumes sizes are multiples of 16.

## Related work

- Andrej Karpathy, [llm.c](https://github.com/karpathy/llm.c) and [nanoGPT](https://github.com/karpathy/nanoGPT): GPT-2 in plain C/CUDA and PyTorch.
- Simon Boehm, [*How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*](https://siboehm.com/articles/22/CUDA-MMM): a much deeper walk through the same CUDA GEMM path.
- [Transformer Explainer](https://poloclub.github.io/transformer-explainer/): an interactive view of GPT-2's attention.

## Tech

C++20 · CMake · CUDA · cuBLAS · GoogleTest · `std::thread` / `mutex` / `condition_variable` · ARM NEON (auto-vectorized) · PyTorch + Hugging Face Transformers (weight export only)
