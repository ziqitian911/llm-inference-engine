// Measure the two ceilings of this machine, so every other benchmark has a ruler:
//
//   memory bandwidth (GB/s)  - how fast data can be streamed from DRAM
//   peak compute (GFLOPS)    - how fast the cores can do fp32 multiply-adds
//
// A kernel is memory-bound when it runs near the bandwidth ceiling, and compute-bound
// when it runs near the compute ceiling (the "roofline" model).
//
// Kernels (STREAM-style, arrays far larger than any cache):
//   read   s += a[i]              4 bytes / element  (closest to GEMV: weights are only read)
//   copy   c[i] = a[i]            8 bytes / element
//   triad  a[i] = b[i] + s * c[i] 12 bytes / element
//   fma    acc = acc * x + y on 64 independent accumulators, no memory traffic
//
// Bytes count only what the program asks for (STREAM convention). Hardware may move more
// (e.g. reading a cache line before writing it), so the write kernels can look a bit slower.
//
// Every kernel is run with 1, 2, 4, ... threads. The single-thread numbers matter most
// for now, because the engine's GPT-2 forward pass runs on one thread.

#include "bench_common.h"

#include <latch>
#include <memory>

using namespace bench;

// 4 floats = one 128-bit register (NEON on ARM, SSE on x86)
typedef float v4 __attribute__((vector_size(16)));

static inline v4 load4(const float *p)
{
    v4 v;
    __builtin_memcpy(&v, p, sizeof(v)); // unaligned-safe load
    return v;
}

static inline void store4(float *p, v4 v)
{
    __builtin_memcpy(p, &v, sizeof(v));
}

// Run kernel(tid, begin, end) on nt threads over [0, n). Thread creation is not timed:
// all threads first wait on a latch, the clock starts when they are released together.
template <class F>
static double run_parallel(int nt, size_t n, F &&kernel)
{
    std::latch ready(nt), go(1);
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (int t = 0; t < nt; t++)
    {
        threads.emplace_back(
            [&, t]
            {
                const size_t begin = n * t / nt;
                const size_t end = n * (t + 1) / nt;
                ready.count_down();
                go.wait();
                kernel(t, begin, end);
            });
    }
    ready.wait();
    const auto t0 = Clock::now();
    go.count_down();
    for (auto &th : threads)
        th.join();
    return seconds_between(t0, Clock::now());
}

int main(int argc, char **argv)
{
    const Args args = parse_args(argc, argv);
    prefer_performance_cores();
    const Env env = capture_env();
    print_env(env);
    preheat(args.preheat_s);

    // 32 Mi floats = 128 MB per array, 384 MB total: far beyond L2 and the system cache.
    const size_t N = args.quick ? (size_t(8) << 20) : (size_t(32) << 20);
    std::unique_ptr<float[]> a(new float[N]), b(new float[N]), c(new float[N]);
    fill_random(a.get(), N, 1);
    fill_random(b.get(), N, 2);
    fill_random(c.get(), N, 3);

    const long long fma_iters = args.quick ? 2'000'000 : 10'000'000; // per thread
    constexpr int ACC = 64; // independent accumulators: enough to hide FMA latency

    std::vector<int> thread_counts;
    for (int t : {1, 2, 4, 6, 8, 10, 12, 14, 16, 24, 32})
        if (t <= env.hw_threads)
            thread_counts.push_back(t);
    if (args.quick)
        thread_counts = {1, env.hw_threads};

    std::vector<float> partial(64, 0.0f); // per-thread results, so the work cannot be optimized away
    volatile float sink = 0;

    CsvWriter csv(args.out_dir, "roofline", env,
                  {"kernel", "threads", "unit", "work_per_run", "n", "best", "median", "p10", "p90",
                   "t_min_ms", "t_median_ms", "samples_ms"});

    std::cout << std::left << std::setw(8) << "kernel" << std::right << std::setw(8) << "threads"
              << std::setw(12) << "best" << std::setw(12) << "median" << std::setw(12) << "p10"
              << "   unit\n";

    for (int nt : thread_counts)
    {
        const float s = 0.5f;

        // Kernels use 4-wide vectors explicitly (vector_size works in GCC and Clang: NEON on
        // ARM, SSE on x86). Left to itself the compiler unrolled these loops but kept them
        // scalar, which measured the core's scalar speed instead of the memory system.
        auto read_kernel = [&](int tid, size_t begin, size_t end)
        {
            v4 acc[8] = {}; // 8 independent sums, so adds do not wait on each other
            size_t i = begin;
            for (; i + 32 <= end; i += 32)
                for (int j = 0; j < 8; j++)
                    acc[j] += load4(a.get() + i + 4 * j);
            float sum = 0;
            for (; i < end; i++)
                sum += a[i];
            for (const v4 &v : acc)
                sum += v[0] + v[1] + v[2] + v[3];
            partial[tid] = sum;
        };
        auto copy_kernel = [&](int, size_t begin, size_t end)
        {
            size_t i = begin;
            for (; i + 4 <= end; i += 4)
                store4(c.get() + i, load4(a.get() + i));
            for (; i < end; i++)
                c[i] = a[i];
        };
        auto triad_kernel = [&](int, size_t begin, size_t end)
        {
            size_t i = begin;
            for (; i + 4 <= end; i += 4)
                store4(a.get() + i, load4(b.get() + i) + s * load4(c.get() + i));
            for (; i < end; i++)
                a[i] = b[i] + s * c[i];
        };
        auto fma_kernel = [&](int tid, size_t, size_t)
        {
            v4 acc[ACC / 4];
            for (int j = 0; j < ACC / 4; j++)
                acc[j] = v4{1.0f, 1.001f, 1.002f, 1.003f} + (float)j;
            const float x = 0.999999f, y = 1e-7f; // keeps values bounded, no denormals
            for (long long it = 0; it < fma_iters; it++)
                for (int j = 0; j < ACC / 4; j++)
                    acc[j] = acc[j] * x + y; // fused into one FMA instruction (fp-contract)
            float sum = 0;
            for (const v4 &v : acc)
                sum += v[0] + v[1] + v[2] + v[3];
            partial[tid] = sum;
        };

        struct K
        {
            std::string name, unit;
            double work; // bytes or flops per run
        };
        const std::vector<K> kernels = {
            {"read", "GB/s", 4.0 * N},
            {"copy", "GB/s", 8.0 * N},
            {"triad", "GB/s", 12.0 * N},
            {"fma", "GFLOPS", 2.0 * ACC * fma_iters * nt},
        };
        const std::vector<Variant> variants = {
            {"read", [&] { double t = run_parallel(nt, N, read_kernel); sink = sink + partial[0]; return t; }},
            {"copy", [&] { return run_parallel(nt, N, copy_kernel); }},
            {"triad", [&] { return run_parallel(nt, N, triad_kernel); }},
            {"fma", [&] { double t = run_parallel(nt, N, fma_kernel); sink = sink + partial[0]; return t; }},
        };

        auto samples = run_interleaved(variants, args.quick ? 0.2 : 0.6, 5, 30);

        for (size_t k = 0; k < kernels.size(); k++)
        {
            const Stats st = summarize(samples[k]);
            const double w = kernels[k].work / 1e9;
            const double best = w / st.min, median = w / st.median;
            const double p10 = w / st.p90; // slow end: 90th percentile time = 10th percentile speed
            const double p90 = w / st.p10;

            std::cout << std::left << std::setw(8) << kernels[k].name << std::right << std::setw(8) << nt
                      << std::fixed << std::setprecision(1) << std::setw(12) << best << std::setw(12)
                      << median << std::setw(12) << p10 << "   " << kernels[k].unit << "\n";

            csv.row({kernels[k].name, std::to_string(nt), kernels[k].unit, fmt(kernels[k].work, 10),
                     std::to_string(st.n), fmt(best), fmt(median), fmt(p10), fmt(p90),
                     fmt(st.min * 1e3), fmt(st.median * 1e3), join_samples(samples[k], 1e3)});
        }
        std::cout << "\n";
    }

    std::cout << "results: " << csv.path << "\n";
    return 0;
}
