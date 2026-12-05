#pragma once
// Shared helpers for the benchmark programs: bench_roofline, bench_gemm, bench_kvcache.
//
// Methodology (why the numbers can be trusted):
//   1) A number is a distribution, not one run. Every timed run is kept as a sample, and
//      we report min / p10 / median / p90 / max. The raw samples go into the CSV too.
//   2) Variants that are compared against each other run interleaved (A B A B ...), not
//      one after another (A A A B B B). Slow drift such as thermal throttling or a
//      background process then hits every variant equally instead of only the last one.
//   3) A sentinel workload is timed at the start and at the end of the run. If the two
//      differ by more than a few percent, the machine changed state during the run and
//      the whole run should be redone.
//   4) Correctness is checked before anything is timed. A fast wrong result is not recorded
//      as a valid result: the CSV has a "correct" column.
//   5) Every CSV row carries commit, dirty flag, compiler, build type, CPU and power
//      source, so any number can be traced back to the code and machine that produced it.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <pthread.h>
#include <sys/sysctl.h>
#endif

#ifdef __linux__
#include <unistd.h>
#endif

#ifndef BENCH_BUILD_TYPE
#define BENCH_BUILD_TYPE "unknown"
#endif

namespace bench
{

// ---------------------------------------------------------------- timing

using Clock = std::chrono::steady_clock;

inline double seconds_between(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double>(b - a).count();
}

// ---------------------------------------------------------------- statistics

struct Stats
{
    int n = 0;
    double min = 0, p10 = 0, median = 0, p90 = 0, max = 0, mean = 0, stddev = 0;
};

// Percentile with linear interpolation between the two nearest ranks; v must be sorted.
inline double percentile(const std::vector<double> &v, double q)
{
    if (v.empty())
        return 0.0;
    const double pos = q * (v.size() - 1);
    const size_t lo = (size_t)std::floor(pos);
    const size_t hi = std::min(lo + 1, v.size() - 1);
    const double frac = pos - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

inline Stats summarize(std::vector<double> v)
{
    Stats s;
    s.n = (int)v.size();
    if (v.empty())
        return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    s.p10 = percentile(v, 0.10);
    s.median = percentile(v, 0.50);
    s.p90 = percentile(v, 0.90);

    double sum = 0;
    for (double x : v)
        sum += x;
    s.mean = sum / v.size();

    double sq = 0;
    for (double x : v)
        sq += (x - s.mean) * (x - s.mean);
    s.stddev = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return s;
}

// ---------------------------------------------------------------- interleaved runner

// One thing to time. run() does its own timing and returns the seconds of the part that
// should be measured, so setup (e.g. picking a weight copy) stays out of the number.
struct Variant
{
    std::string name;
    std::function<double()> run;
};

// Time all variants interleaved.
//   - each variant runs once as warm-up (not recorded); its time decides how many
//     samples it gets: about budget_s seconds of work, clamped to [min_reps, max_reps]
//   - then round r runs every variant that still needs samples, in alternating order
//     (forward on even rounds, backward on odd rounds) so no variant is always first
// Returns the samples (in seconds) of each variant, in the same order as `variants`.
inline std::vector<std::vector<double>> run_interleaved(
    const std::vector<Variant> &variants,
    double budget_s,
    int min_reps,
    int max_reps)
{
    const size_t n = variants.size();
    std::vector<int> reps(n);
    for (size_t i = 0; i < n; i++)
    {
        const double t = std::max(variants[i].run(), 1e-9); // warm-up
        reps[i] = std::clamp((int)(budget_s / t), min_reps, max_reps);
    }

    std::vector<std::vector<double>> samples(n);
    const int rounds = *std::max_element(reps.begin(), reps.end());
    for (int r = 0; r < rounds; r++)
    {
        for (size_t k = 0; k < n; k++)
        {
            const size_t i = (r % 2 == 0) ? k : n - 1 - k;
            if (r < reps[i])
                samples[i].push_back(variants[i].run());
        }
    }
    return samples;
}

// ---------------------------------------------------------------- sentinel

// Median time of a fixed reference workload. Call it at the start and at the end of a run.
inline double sentinel(const std::function<double()> &fn, int reps = 15)
{
    fn(); // warm-up
    std::vector<double> s;
    for (int i = 0; i < reps; i++)
        s.push_back(fn());
    return summarize(s).median;
}

// Print how much the sentinel moved; returns the drift in percent.
inline double report_drift(double before_s, double after_s)
{
    const double drift = (after_s - before_s) / before_s * 100.0;
    std::cout << "\nsentinel: start " << std::fixed << std::setprecision(3) << before_s * 1e3
              << " ms, end " << after_s * 1e3 << " ms, drift " << std::showpos
              << std::setprecision(1) << drift << std::noshowpos << " %\n";
    if (std::abs(drift) > 5.0)
        std::cout << "WARNING: machine state changed during the run (|drift| > 5 %). "
                     "Close other programs, plug in power, and run again.\n";
    else
        std::cout << "sentinel OK (|drift| <= 5 %)\n";
    return drift;
}

// ---------------------------------------------------------------- environment

inline std::string trim(std::string s)
{
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
        s.pop_back();
    size_t i = 0;
    while (i < s.size() && s[i] == ' ')
        i++;
    return s.substr(i);
}

// Run a shell command and return its stdout (trimmed). Empty string on failure.
inline std::string shell(const std::string &cmd)
{
    std::string out;
    FILE *p = popen(cmd.c_str(), "r");
    if (!p)
        return out;
    char buf[256];
    while (fgets(buf, sizeof(buf), p))
        out += buf;
    pclose(p);
    return trim(out);
}

struct Env
{
    std::string timestamp;      // 2026-11-13T16:20:00
    std::string file_stamp;     // 20261113-162000
    std::string commit;         // short hash of HEAD
    std::string dirty;          // "clean" or "dirty" (tracked files changed since HEAD)
    std::string cpu;            // Apple M4 Pro
    std::string compiler;       // __VERSION__
    std::string build_type;     // CMAKE_BUILD_TYPE
    int hw_threads = 0;         // std::thread::hardware_concurrency
    int perf_cores = 0;         // P cores (Apple only, 0 = unknown)
    long long l2_bytes = 0;     // L2 per P cluster (Apple) / per core (Linux), 0 = unknown
    std::string power;          // "AC Power" / "Battery Power" / "unknown"
    std::string low_power_mode; // "0" / "1" / "unknown"
};

#ifdef __APPLE__
inline std::string sysctl_string(const char *name)
{
    char buf[256] = {};
    size_t len = sizeof(buf);
    if (sysctlbyname(name, buf, &len, nullptr, 0) != 0)
        return "unknown";
    return buf;
}

inline long long sysctl_int(const char *name)
{
    long long v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname(name, &v, &len, nullptr, 0) != 0)
        return 0;
    return len == sizeof(int) ? (long long)*(int *)&v : v;
}
#endif

inline Env capture_env()
{
    Env e;
    std::time_t t = std::time(nullptr);
    std::tm tm = *std::localtime(&t);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm);
    e.timestamp = buf;
    std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &tm);
    e.file_stamp = buf;

    e.commit = shell("git rev-parse --short HEAD 2>/dev/null");
    if (e.commit.empty())
        e.commit = "unknown";
    e.dirty = shell("git status --porcelain --untracked-files=no 2>/dev/null").empty() ? "clean" : "dirty";

#ifdef __VERSION__
    e.compiler = __VERSION__;
#else
    e.compiler = "unknown";
#endif
    e.build_type = BENCH_BUILD_TYPE;
    e.hw_threads = (int)std::thread::hardware_concurrency();

#ifdef __APPLE__
    e.cpu = sysctl_string("machdep.cpu.brand_string");
    e.perf_cores = (int)sysctl_int("hw.perflevel0.physicalcpu");
    e.l2_bytes = sysctl_int("hw.perflevel0.l2cachesize");
    std::string ps = shell("pmset -g ps | head -1");
    size_t a = ps.find('\''), b = ps.rfind('\'');
    e.power = (a != std::string::npos && b > a) ? ps.substr(a + 1, b - a - 1) : "unknown";
    // older macOS: "lowpowermode 0/1"; newer macOS: "powermode 0/1/2" (0 auto, 1 low power, 2 high power)
    e.low_power_mode = shell("pmset -g | awk '/powermode/ {print $2; exit}'");
    if (e.low_power_mode.empty())
        e.low_power_mode = "unknown";
#else
    e.cpu = shell("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2");
    if (e.cpu.empty())
        e.cpu = "unknown";
#ifdef _SC_LEVEL2_CACHE_SIZE
    e.l2_bytes = sysconf(_SC_LEVEL2_CACHE_SIZE);
#endif
    e.power = "unknown";
    e.low_power_mode = "unknown";
#endif
    return e;
}

inline void print_env(const Env &e)
{
    std::cout << "time        " << e.timestamp << "\n"
              << "commit      " << e.commit << " (" << e.dirty << ")\n"
              << "cpu         " << e.cpu << ", " << e.hw_threads << " threads";
    if (e.perf_cores)
        std::cout << " (" << e.perf_cores << " P cores)";
    std::cout << "\n"
              << "L2          " << e.l2_bytes / (1024 * 1024) << " MB\n"
              << "compiler    " << e.compiler << "\n"
              << "build type  " << e.build_type << "\n"
              << "power       " << e.power << ", low power mode " << e.low_power_mode << "\n";

    if (e.build_type != "Release")
        std::cout << "\nWARNING: build type is not Release. CPU numbers will be meaningless.\n"
                     "         Reconfigure: cmake -B build -DCMAKE_BUILD_TYPE=Release\n";
    if (e.dirty == "dirty")
        std::cout << "\nNOTE: working tree is dirty; the commit hash does not fully describe the code.\n";
    if (e.power != "AC Power" && e.power != "unknown")
        std::cout << "\nWARNING: not on AC power. Plug in for stable numbers.\n";
    if (e.low_power_mode == "1")
        std::cout << "\nWARNING: Low Power Mode is on. Turn it off for stable numbers.\n";
    std::cout << std::endl;
}

// Ask the scheduler to prefer performance cores for this thread. Threads created later
// by this thread inherit the QoS class. macOS has no hard core pinning, so this is a hint.
inline void prefer_performance_cores()
{
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

// ---------------------------------------------------------------- CSV

inline std::string csv_escape(const std::string &s)
{
    if (s.find_first_of(",\"\n") == std::string::npos)
        return s;
    std::string out = "\"";
    for (char c : s)
    {
        if (c == '"')
            out += "\"\"";
        else
            out += c;
    }
    return out + "\"";
}

inline std::string fmt(double v, int precision = 6)
{
    std::ostringstream os;
    os << std::setprecision(precision) << v;
    return os.str();
}

// Raw samples joined with ';', converted with `scale` (e.g. 1e3 for seconds -> ms).
inline std::string join_samples(const std::vector<double> &s, double scale)
{
    std::ostringstream os;
    os << std::setprecision(6);
    for (size_t i = 0; i < s.size(); i++)
    {
        if (i)
            os << ';';
        os << s[i] * scale;
    }
    return os.str();
}

// CSV file whose every row starts with the environment columns.
class CsvWriter
{
private:
    std::ofstream file;
    std::vector<std::string> env_values;
    size_t n_columns;

public:
    std::string path;

    CsvWriter(const std::string &out_dir, const std::string &name, const Env &env,
              const std::vector<std::string> &columns)
    {
        std::filesystem::create_directories(out_dir);
        path = out_dir + "/" + name + "_" + env.file_stamp + "_" + env.commit + ".csv";
        file.open(path);
        if (!file)
            throw std::runtime_error("cannot open " + path);

        const std::vector<std::string> env_columns = {
            "timestamp", "commit", "dirty", "cpu", "compiler", "build_type",
            "hw_threads", "power", "low_power_mode"};
        env_values = {env.timestamp, env.commit, env.dirty, env.cpu, env.compiler,
                      env.build_type, std::to_string(env.hw_threads), env.power,
                      env.low_power_mode};

        n_columns = columns.size();
        bool first = true;
        for (const auto &c : env_columns)
        {
            file << (first ? "" : ",") << c;
            first = false;
        }
        for (const auto &c : columns)
            file << "," << c;
        file << "\n";
    }

    void row(const std::vector<std::string> &values)
    {
        if (values.size() != n_columns)
            throw std::logic_error("CsvWriter: wrong number of values in " + path);
        bool first = true;
        for (const auto &v : env_values)
        {
            file << (first ? "" : ",") << csv_escape(v);
            first = false;
        }
        for (const auto &v : values)
            file << "," << csv_escape(v);
        file << "\n";
        file.flush(); // a crash halfway still leaves the rows written so far
    }
};

// ---------------------------------------------------------------- command line

struct Args
{
    bool quick = false;                    // --quick: fewer configs and samples (smoke test)
    std::string out_dir = "bench/results"; // --out DIR
    double preheat_s = 0;                  // --preheat SECONDS: full load before measuring
    int tokens = 20;                       // --tokens N: tokens to generate (bench_kvcache phase 1)
    bool headline_only = false;            // --headline-only: bench_kvcache runs phase 1 only
};

inline Args parse_args(int argc, char **argv)
{
    Args a;
    for (int i = 1; i < argc; i++)
    {
        std::string s = argv[i];
        if (s == "--quick")
            a.quick = true;
        else if (s == "--out" && i + 1 < argc)
            a.out_dir = argv[++i];
        else if (s == "--preheat" && i + 1 < argc)
            a.preheat_s = std::stod(argv[++i]);
        else if (s == "--tokens" && i + 1 < argc)
            a.tokens = std::stoi(argv[++i]);
        else if (s == "--headline-only")
            a.headline_only = true;
        else
        {
            std::cerr << "usage: " << argv[0]
                      << " [--quick] [--out DIR] [--preheat SECONDS] [--tokens N] [--headline-only]\n";
            std::exit(1);
        }
    }
    return a;
}

// Keep every core busy for `seconds`, so the machine reaches its steady (hot) state before
// measuring. Otherwise a laptop starts cool and slows down during the run (we measured ~7 %
// drift over 9 minutes without this). Uses all hardware threads, like the heaviest benchmarks.
inline void preheat(double seconds)
{
    if (seconds <= 0)
        return;
    std::cout << "preheating for " << seconds << " s (all cores busy) ..." << std::flush;
    const auto end = Clock::now() + std::chrono::duration<double>(seconds);
    const int n = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> threads;
    std::vector<float> out(n);
    for (int t = 0; t < n; t++)
    {
        threads.emplace_back(
            [&, t]
            {
                float acc[16];
                for (int j = 0; j < 16; j++)
                    acc[j] = 1.0f + j;
                while (Clock::now() < end)
                    for (int it = 0; it < 100000; it++)
                        for (int j = 0; j < 16; j++)
                            acc[j] = acc[j] * 0.999999f + 1e-7f;
                out[t] = acc[0];
            });
    }
    for (auto &th : threads)
        th.join();
    std::cout << " done\n\n";
}

// ---------------------------------------------------------------- data

// Fill with pseudo-random values in [-1, 1). Random (not all 1.0) so that an indexing
// bug produces a wrong answer instead of the same sum by accident.
inline void fill_random(float *p, size_t n, uint32_t seed)
{
    uint32_t x = seed ? seed : 1;
    for (size_t i = 0; i < n; i++)
    {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        p[i] = (float)((x >> 8) * (1.0 / 8388608.0)) - 1.0f; // 24 bits -> [0, 2) -> [-1, 1)
    }
}

} // namespace bench
