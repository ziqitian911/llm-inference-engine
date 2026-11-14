// CPU GEMM benchmark: C[M,N] = A[M,K] x B[K,N]
//
// Part 1 - square matrices (the M2 story): naive -> reorder -> blocked -> threads.
//
// Part 2 - the real GPT-2 small shapes, sweeping T (= M, tokens per forward pass):
//   attn.c_attn  [T,768]  x [768,2304]
//   attn.c_proj  [T,768]  x [768,768]
//   mlp.c_fc     [T,768]  x [768,3072]
//   mlp.c_proj   [T,3072] x [3072,768]
//   lm_head      [T,768]  x [768,50257]   (plus the engine's own lm_head, T = 1)
//
//   The weights B are read once per call no matter what T is, while the work grows with T.
//   So arithmetic intensity (FLOPs per byte moved) is about T/2, and sweeping T sweeps
//   across the roofline: small T (decode) should be memory-bound, large T (prefill)
//   compute-bound. Where the GFLOPS curve stops rising is where the bottleneck changes.
//
// Hot vs cold weights:
//   hot  = the same B every call. If B fits in cache (c_attn is 7 MB, L2 is 16 MB), every
//          call after the first reads it from cache, not DRAM.
//   cold = rotate over enough copies of B (>= 256 MB in total) that every call reads from
//          DRAM. This is what real inference sees: 12 layers of different weights, ~500 MB.
//   lm_head (154 MB) never fits in cache, so it is only measured cold.
//
// Correctness: every (shape, mode) is spot-checked against a double-precision reference
// on 256 random entries plus the corners, with a tolerance derived from fp32 rounding.
// Timing includes allocating and zeroing C, exactly as the engine's matmul() does.

#include "bench_common.h"
#include "gemm.h"
#include "gpt2.h"
#include "tensor.h"

#include <limits>
#include <random>

using namespace bench;

// Spot-check C against a double-precision dot product. get_a(i,k), get_b(k,j), get_c(i,j)
// hide the memory layout, so the same check works for the engine's lm_head ([V,K] weights).
template <class GA, class GB, class GC>
static bool spot_check(int M, int K, int N, GA get_a, GB get_b, GC get_c)
{
    std::mt19937 rng(123);
    std::vector<std::pair<int, int>> points = {{0, 0}, {0, N - 1}, {M - 1, 0}, {M - 1, N - 1}};
    for (int s = 0; s < 256; s++)
        points.push_back({(int)(rng() % M), (int)(rng() % N)});

    const double eps = std::numeric_limits<float>::epsilon();
    for (auto [i, j] : points)
    {
        double ref = 0, mag = 0;
        for (int k = 0; k < K; k++)
        {
            const double p = (double)get_a(i, k) * get_b(k, j);
            ref += p;
            mag += std::abs(p);
        }
        // fp32 summation error bound: about K * eps * sum|a*b|
        const double tol = 2.0 * K * eps * mag + 1e-6;
        if (std::abs(get_c(i, j) - ref) > tol)
            return false;
    }
    return true;
}

// Make `copies` random tensors of `shape`.
static std::vector<Tensor> make_copies(const std::vector<int> &shape, int copies, uint32_t seed)
{
    std::vector<Tensor> v;
    v.reserve(copies);
    for (int c = 0; c < copies; c++)
    {
        v.emplace_back(shape);
        fill_random(v.back().begin(), v.back().size(), seed + 7919 * c);
    }
    return v;
}

struct ModeSpec
{
    std::string name;
    MatmulMode mode;
    int bs;
};

int main(int argc, char **argv)
{
    const Args args = parse_args(argc, argv);
    prefer_performance_cores();
    const Env env = capture_env();
    print_env(env);
    preheat(args.preheat_s);

    const double budget = args.quick ? 0.15 : 0.5; // seconds of samples per variant
    const int min_reps = args.quick ? 3 : 5;
    const int max_reps = args.quick ? 10 : 30;
    const double cold_bytes = 256.0 * 1024 * 1024; // total size of the rotated weight copies
    volatile float sink = 0;

    CsvWriter csv(args.out_dir, "gemm", env,
                  {"part", "shape", "M", "K", "N", "mode", "weights", "copies", "working_set_mb",
                   "flops", "bytes", "intensity", "correct", "n", "t_min_ms", "t_p10_ms", "t_median_ms",
                   "t_p90_ms", "t_max_ms", "gflops_best", "gflops_median", "gbs_best", "gbs_median",
                   "samples_ms"});

    // Time a set of variants on one shape (interleaved) and write one row per variant.
    auto measure = [&](const std::string &part, const std::string &shape, int M, int K, int N,
                       const std::string &weights, int copies,
                       const std::vector<std::string> &names, const std::vector<bool> &correct,
                       const std::vector<Variant> &variants, int min_r)
    {
        auto samples = run_interleaved(variants, budget, min_r, max_reps);

        const double flops = 2.0 * M * K * N;
        const double bytes = 4.0 * ((double)M * K + (double)K * N + (double)M * N); // each matrix once
        const double ws_mb = bytes / (1024 * 1024);

        for (size_t v = 0; v < variants.size(); v++)
        {
            const Stats st = summarize(samples[v]);
            const double gf_best = flops / st.min / 1e9, gf_med = flops / st.median / 1e9;
            const double gb_best = bytes / st.min / 1e9, gb_med = bytes / st.median / 1e9;

            std::cout << std::left << std::setw(12) << shape << std::right << " M=" << std::setw(4) << M
                      << "  " << std::left << std::setw(16) << names[v] << std::setw(5) << weights
                      << std::right << std::fixed << std::setprecision(3) << std::setw(11)
                      << st.median * 1e3 << " ms" << std::setprecision(1) << std::setw(9)
                      << gf_med << " GFLOPS" << std::setw(8) << gb_med << " GB/s"
                      << "  +-" << std::setprecision(0) << std::setw(3)
                      << (st.p90 - st.p10) / st.median * 50.0 << "%"
                      << "  n=" << std::setw(2) << st.n << "  " << (correct[v] ? "ok" : "WRONG") << "\n";

            csv.row({part, shape, std::to_string(M), std::to_string(K), std::to_string(N), names[v],
                     weights, std::to_string(copies), fmt(ws_mb), fmt(flops, 12), fmt(bytes, 12),
                     fmt(flops / bytes), correct[v] ? "yes" : "NO", std::to_string(st.n),
                     fmt(st.min * 1e3), fmt(st.p10 * 1e3), fmt(st.median * 1e3), fmt(st.p90 * 1e3),
                     fmt(st.max * 1e3), fmt(gf_best), fmt(gf_med), fmt(gb_best), fmt(gb_med),
                     join_samples(samples[v], 1e3)});
        }
    };

    // Build a timed variant for matmul(A, B[next copy], mode).
    auto matmul_variant = [&](const ModeSpec &ms, const Tensor &A, const std::vector<Tensor> &Bs)
    {
        // capture pointers by value: the lambda outlives this call (but not A / Bs)
        return Variant{ms.name, [&sink, ms, a = &A, bs = &Bs, next = size_t(0)]() mutable
                       {
                           const Tensor &B = (*bs)[next++ % bs->size()];
                           const auto t0 = Clock::now();
                           Tensor C = matmul(*a, B, ms.mode, ms.bs);
                           const double t = seconds_between(t0, Clock::now());
                           sink = sink + C[0];
                           return t;
                       }};
    };

    auto check_matmul = [&](const ModeSpec &ms, const Tensor &A, const Tensor &B)
    {
        const int M = A.dim(0), K = A.dim(1), N = B.dim(1);
        Tensor C = matmul(A, B, ms.mode, ms.bs);
        return spot_check(
            M, K, N, [&](int i, int k) { return A[i * K + k]; }, [&](int k, int j) { return B[k * N + j]; },
            [&](int i, int j) { return C[i * N + j]; });
    };

    // ---- sentinel: square 512, reorder, hot
    Tensor sA = make_copies({512, 512}, 1, 11)[0];
    Tensor sB = make_copies({512, 512}, 1, 12)[0];
    auto sentinel_fn = [&]
    {
        const auto t0 = Clock::now();
        Tensor C = matmul(sA, sB, MatmulMode::Reorder);
        const double t = seconds_between(t0, Clock::now());
        sink = sink + C[0];
        return t;
    };
    const double sentinel_before = sentinel(sentinel_fn);

    // =========================================================== part 1: square
    std::cout << "=== part 1: square matrices ===\n";
    const std::vector<ModeSpec> square_modes = {
        {"naive", MatmulMode::Naive, 0},
        {"reorder", MatmulMode::Reorder, 0},
        {"blocked-64", MatmulMode::Blocked, 64},
        {"threaded", MatmulMode::Threaded, 0},
        {"threadedpool", MatmulMode::ThreadedPool, 0},
    };
    const std::vector<int> square_sizes = args.quick ? std::vector<int>{256, 512}
                                                     : std::vector<int>{256, 512, 1024, 2048};
    for (int n : square_sizes)
    {
        Tensor A = make_copies({n, n}, 1, 21)[0];
        std::vector<Tensor> Bs = make_copies({n, n}, 1, 22);

        std::vector<std::string> names;
        std::vector<bool> correct;
        std::vector<Variant> variants;
        for (const auto &ms : square_modes)
        {
            names.push_back(ms.name);
            correct.push_back(check_matmul(ms, A, Bs[0]));
            variants.push_back(matmul_variant(ms, A, Bs));
        }
        // naive at 2048 takes ~20 s per run: allow 3 samples instead of 5
        measure("square", "square", n, n, n, "hot", 1, names, correct, variants, n >= 2048 ? 3 : min_reps);
        std::cout << "\n";
    }

    // =========================================================== part 2: GPT-2 shapes
    std::cout << "=== part 2: GPT-2 small shapes, sweep T ===\n";
    struct Shape
    {
        std::string name;
        int K, N;
    };
    const std::vector<Shape> shapes = {
        {"attn.c_attn", 768, 2304},
        {"attn.c_proj", 768, 768},
        {"mlp.c_fc", 768, 3072},
        {"mlp.c_proj", 3072, 768},
        {"lm_head", 768, 50257},
    };
    const std::vector<ModeSpec> gpt_modes = {
        {"reorder", MatmulMode::Reorder, 0}, // what the engine uses today
        {"threadedpool", MatmulMode::ThreadedPool, 0},
    };
    const std::vector<int> Ts = args.quick ? std::vector<int>{1, 16, 128}
                                           : std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128, 256, 512};

    for (const auto &sh : shapes)
    {
        const double b_bytes = 4.0 * sh.K * sh.N;
        const int cold_copies = std::max(2, (int)std::ceil(cold_bytes / b_bytes));
        const bool can_be_hot = b_bytes < env.l2_bytes || env.l2_bytes == 0;

        std::vector<std::pair<std::string, int>> weight_modes = {{"cold", cold_copies}};
        if (can_be_hot)
            weight_modes.push_back({"hot", 1});

        for (const auto &[wname, copies] : weight_modes)
        {
            std::vector<Tensor> Bs = make_copies({sh.K, sh.N}, copies, 31);

            for (int T : Ts)
            {
                Tensor A = make_copies({T, sh.K}, 1, 41 + T)[0];

                std::vector<std::string> names;
                std::vector<bool> correct;
                std::vector<Variant> variants;
                for (const auto &ms : gpt_modes)
                {
                    names.push_back(ms.name);
                    correct.push_back(check_matmul(ms, A, Bs[0]));
                    variants.push_back(matmul_variant(ms, A, Bs));
                }
                measure("gpt2", sh.name, T, sh.K, sh.N, wname, copies, names, correct, variants, min_reps);
            }
            std::cout << "\n";
        }
    }

    // The engine's real lm_head: dot product of the last row with each row of wte [V, K].
    // Same FLOPs and bytes as lm_head matmul at T = 1, but a different memory layout.
    {
        const int K = 768, V = 50257;
        const int copies = std::max(2, (int)std::ceil(cold_bytes / (4.0 * K * V)));
        std::vector<Tensor> wtes = make_copies({V, K}, copies, 51);
        Tensor x = make_copies({1, K}, 1, 52)[0];

        Tensor out = lm_head(x, wtes[0]);
        const bool ok = spot_check(
            1, K, V, [&](int, int k) { return x[k]; }, [&](int k, int j) { return wtes[0][j * K + k]; },
            [&](int, int j) { return out[j]; });

        Variant v{"engine-lm_head", [&, next = size_t(0)]() mutable
                  {
                      const Tensor &w = wtes[next++ % wtes.size()];
                      const auto t0 = Clock::now();
                      Tensor o = lm_head(x, w);
                      const double t = seconds_between(t0, Clock::now());
                      sink = sink + o[0];
                      return t;
                  }};
        measure("gpt2", "lm_head", 1, K, V, "cold", copies, {"engine-lm_head"}, {ok}, {v}, min_reps);
    }

    report_drift(sentinel_before, sentinel(sentinel_fn));
    std::cout << "results: " << csv.path << "\n";
    return 0;
}
