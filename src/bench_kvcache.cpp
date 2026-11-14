// KV cache benchmark for GPT-2 small. Run from the project root (reads model/gpt2.bin).
//
// Phase 1 - headline: generate 20 tokens after "Hello, world!" with and without KV cache,
//           interleaved, several times. Both must produce exactly the same ids.
//
// Phase 2 - full context: one greedy generation with KV cache all the way to 1024 tokens
//           (the context limit), timing every step separately (forward and lm_head apart).
//           Checked against the PyTorch reference ids and against generate().
//
// Phase 3 - single-step latency at context length L = 8 ... 1024:
//           the cost of producing token L+1 once L tokens exist.
//             no cache: forward all L tokens from scratch, then lm_head.
//                       (this is also the prefill time / time-to-first-token for an L-token prompt)
//             cache:    the first L-1 tokens are already cached; forward 1 token, then lm_head.
//           Both see the same L tokens, so both must pick the same next token.
//           Measuring single steps lets us go up to L = 1024: a full no-cache generation to
//           1024 tokens would take far too long to repeat (cost grows ~L^2 per step).
//
// Theory to compare against (fit in python/plot_bench.py):
//   no cache step(L) ~ a + b*L + c*L^2   (every linear recomputes L rows; attention is L x L)
//   cache    step(L) ~ a' + b'*L         (one row through the linears; attention reads L K/V rows)

#include "bench_common.h"
#include "gpt2.h"
#include "loader.h"

using namespace bench;

using WeightMap = std::unordered_map<std::string, Tensor>;

static int argmax(const Tensor &t)
{
    return (int)(std::max_element(t.begin(), t.end()) - t.begin());
}

// One step: forward(ids) then lm_head. Returns {forward seconds, lm_head seconds, next id}.
struct StepResult
{
    double forward_s, lm_head_s;
    int next;
};

static StepResult timed_step(const std::vector<int> &ids, const WeightMap &m, const Tensor &wte, KVCache &cache)
{
    const auto t0 = Clock::now();
    Tensor h = forward(ids, m, cache);
    const auto t1 = Clock::now();
    Tensor logits = lm_head(h, wte);
    const auto t2 = Clock::now();
    return {seconds_between(t0, t1), seconds_between(t1, t2), argmax(logits)};
}

int main(int argc, char **argv)
{
    const Args args = parse_args(argc, argv);
    prefer_performance_cores();
    const Env env = capture_env();
    print_env(env);

    std::cout << "loading model/gpt2.bin ...\n";
    const WeightMap m = load_model("model/gpt2.bin");
    const Tensor &wte = m.at("transformer.wte.weight");
    const int context_length = m.at("transformer.wpe.weight").dim(0); // 1024

    const std::vector<int> prompt = {15496, 11, 995, 0}; // "Hello, world!"
    // greedy continuation from PyTorch (HF transformers), first 20 new tokens
    const std::vector<int> expected = {15496, 11, 995, 0, 198, 198, 40, 1101, 7926, 11, 475, 314,
                                       1101, 407, 1654, 644, 284, 466, 13, 198, 198, 40, 1101, 7926};

    preheat(args.preheat_s);

    // ---- sentinel: one cached decode step at L = 64
    KVCache sentinel_cache;
    std::vector<int> sentinel_ids(64, 198);
    forward(std::vector<int>(sentinel_ids.begin(), sentinel_ids.end() - 1), m, sentinel_cache);
    auto sentinel_fn = [&]
    {
        sentinel_cache.len = 63;
        StepResult r = timed_step({198}, m, wte, sentinel_cache);
        return r.forward_s + r.lm_head_s;
    };
    const double sentinel_before = sentinel(sentinel_fn);

    // =========================================================== phase 1: headline
    const int n_new = args.tokens;
    std::cout << "=== phase 1: \"Hello, world!\" + " << n_new << " greedy tokens ===\n";
    {
        CsvWriter csv(args.out_dir, "kv_headline", env,
                      {"mode", "prompt_tokens", "new_tokens", "correct", "n", "t_min_s", "t_p10_s",
                       "t_median_s", "t_p90_s", "t_max_s", "tokens_per_s_median", "samples_s"});
        std::vector<int> out_cache, out_nocache;
        const std::vector<Variant> variants = {
            {"no-cache", [&]
             {
                 const auto t0 = Clock::now();
                 out_nocache = generate(prompt, m, n_new, 0.0f, 50, 1.0f, false);
                 return seconds_between(t0, Clock::now());
             }},
            {"kv-cache", [&]
             {
                 const auto t0 = Clock::now();
                 out_cache = generate(prompt, m, n_new, 0.0f, 50, 1.0f, true);
                 return seconds_between(t0, Clock::now());
             }},
        };
        // a no-cache run of 100 tokens takes ~30 s: fewer repetitions for long runs
        const int reps = args.quick ? 2 : (n_new > 50 ? 5 : 7);
        auto samples = run_interleaved(variants, 0.0, reps, reps);

        // the PyTorch reference covers the first 24 ids; beyond that, both modes must agree
        const size_t n_ref = std::min(expected.size(), out_cache.size());
        auto matches_ref = [&](const std::vector<int> &out)
        { return std::equal(expected.begin(), expected.begin() + n_ref, out.begin()); };
        const bool ok_cache = matches_ref(out_cache) && out_cache == out_nocache;
        const bool ok_nocache = matches_ref(out_nocache) && out_cache == out_nocache;

        double med[2];
        for (int v = 0; v < 2; v++)
        {
            const Stats st = summarize(samples[v]);
            med[v] = st.median;
            const bool ok = v == 0 ? ok_nocache : ok_cache;
            std::cout << std::left << std::setw(10) << variants[v].name << std::right << std::fixed
                      << std::setprecision(3) << "median " << st.median << " s  (p10 " << st.p10 << ", p90 "
                      << st.p90 << ", n=" << st.n << ")  " << std::setprecision(1) << n_new / st.median
                      << " tokens/s  correct: " << (ok ? "yes" : "NO") << "\n";
            csv.row({variants[v].name, std::to_string(prompt.size()), std::to_string(n_new), ok ? "yes" : "NO",
                     std::to_string(st.n), fmt(st.min), fmt(st.p10), fmt(st.median), fmt(st.p90), fmt(st.max),
                     fmt(n_new / st.median), join_samples(samples[v], 1.0)});
        }
        std::cout << "speedup (median): " << std::setprecision(2) << med[0] / med[1] << "x\n\n";
    }

    if (args.headline_only)
    {
        report_drift(sentinel_before, sentinel(sentinel_fn));
        std::cout << "results in " << args.out_dir << "/\n";
        return 0;
    }

    // =========================================================== phase 2: full context
    const int total_len = args.quick ? 256 : context_length;
    std::cout << "=== phase 2: greedy generation with KV cache up to " << total_len << " tokens ===\n";
    std::vector<int> seq = prompt;
    {
        CsvWriter csv(args.out_dir, "kv_generation", env,
                      {"step", "input_tokens", "context_len", "forward_ms", "lm_head_ms", "total_ms"});
        KVCache cache;
        double total = 0, ttft = 0;
        const int n_gen = total_len - (int)prompt.size();

        for (int step = 0; step < n_gen; step++)
        {
            std::vector<int> input = step == 0 ? seq : std::vector<int>{seq.back()};
            StepResult r = timed_step(input, m, wte, cache);
            seq.push_back(r.next);

            const double ms = (r.forward_s + r.lm_head_s) * 1e3;
            total += ms;
            if (step == 0)
                ttft = ms;
            csv.row({std::to_string(step), std::to_string(input.size()), std::to_string(cache.len),
                     fmt(r.forward_s * 1e3), fmt(r.lm_head_s * 1e3), fmt(ms)});

            if ((step + 1) % 100 == 0 || step == n_gen - 1)
                std::cout << "  step " << std::setw(4) << step + 1 << "/" << n_gen << "  context " << std::setw(4)
                          << cache.len << "  this step " << std::fixed << std::setprecision(2) << ms << " ms\n";
        }

        const bool ok_ref = std::equal(expected.begin(), expected.end(), seq.begin());
        std::cout << "first 20 tokens match PyTorch: " << (ok_ref ? "yes" : "NO") << "\n";
        const bool ok_gen = generate(prompt, m, n_gen) == seq;
        std::cout << "matches generate(): " << (ok_gen ? "yes" : "NO") << "\n";
        std::cout << std::setprecision(1) << "time to first token " << ttft << " ms, total " << total / 1e3
                  << " s, " << n_gen / (total / 1e3) << " tokens/s\n\n";
    }

    // =========================================================== phase 3: step latency vs L
    std::cout << "=== phase 3: single-step latency vs context length L ===\n";
    {
        CsvWriter csv(args.out_dir, "kv_step", env,
                      {"mode", "L", "correct", "n", "forward_median_ms", "lm_head_median_ms", "t_min_ms",
                       "t_p10_ms", "t_median_ms", "t_p90_ms", "t_max_ms", "samples_ms"});

        std::vector<int> Ls = {8, 16, 32, 64, 128, 256, 512, 768, 1024};
        if (args.quick)
            Ls = {8, 64, 256};
        Ls.erase(std::remove_if(Ls.begin(), Ls.end(), [&](int L) { return L > (int)seq.size(); }), Ls.end());

        KVCache nocache_cache, kv_cache;

        std::cout << std::setw(6) << "L" << std::setw(16) << "no-cache ms" << std::setw(14) << "cache ms"
                  << std::setw(10) << "speedup" << "   (median, p10-p90 in brackets)\n";

        for (int L : Ls)
        {
            const std::vector<int> all(seq.begin(), seq.begin() + L);
            const std::vector<int> last = {seq[L - 1]};

            // fill the cache with the first L-1 tokens once (not timed)
            kv_cache.len = 0;
            forward(std::vector<int>(all.begin(), all.end() - 1), m, kv_cache);

            std::vector<double> fwd[2], lmh[2];
            int next[2] = {-1, -1};
            const std::vector<Variant> variants = {
                {"no-cache", [&]
                 {
                     nocache_cache.len = 0;
                     StepResult r = timed_step(all, m, wte, nocache_cache);
                     fwd[0].push_back(r.forward_s);
                     lmh[0].push_back(r.lm_head_s);
                     next[0] = r.next;
                     return r.forward_s + r.lm_head_s;
                 }},
                {"kv-cache", [&]
                 {
                     kv_cache.len = L - 1; // rows >= L-1 are simply overwritten again
                     StepResult r = timed_step(last, m, wte, kv_cache);
                     fwd[1].push_back(r.forward_s);
                     lmh[1].push_back(r.lm_head_s);
                     next[1] = r.next;
                     return r.forward_s + r.lm_head_s;
                 }},
            };

            // same number of rounds for both, so they are interleaved the whole time
            const int reps = args.quick ? 3 : (L >= 512 ? 5 : 10);
            auto samples = run_interleaved(variants, 0.0, reps, reps);

            // both modes saw the same L tokens: same next token, and equal to phase 2 if known
            const bool agree = next[0] == next[1] && (L >= (int)seq.size() || next[1] == seq[L]);

            double med[2];
            for (int v = 0; v < 2; v++)
            {
                const Stats st = summarize(samples[v]);
                med[v] = st.median;
                // the first entry of fwd/lmh is the warm-up: drop it so it matches `samples`
                std::vector<double> f(fwd[v].begin() + 1, fwd[v].end()), l(lmh[v].begin() + 1, lmh[v].end());
                csv.row({variants[v].name, std::to_string(L), agree ? "yes" : "NO", std::to_string(st.n),
                         fmt(summarize(f).median * 1e3), fmt(summarize(l).median * 1e3), fmt(st.min * 1e3),
                         fmt(st.p10 * 1e3), fmt(st.median * 1e3), fmt(st.p90 * 1e3), fmt(st.max * 1e3),
                         join_samples(samples[v], 1e3)});
            }
            const Stats s0 = summarize(samples[0]), s1 = summarize(samples[1]);
            std::cout << std::setw(6) << L << std::fixed << std::setprecision(2) << std::setw(10) << s0.median * 1e3
                      << " [" << std::setprecision(0) << (s0.p90 - s0.p10) / s0.median * 100 << "%]"
                      << std::setprecision(2) << std::setw(9) << s1.median * 1e3 << " [" << std::setprecision(0)
                      << (s1.p90 - s1.p10) / s1.median * 100 << "%]" << std::setprecision(1) << std::setw(8)
                      << med[0] / med[1] << "x   " << (agree ? "ok" : "MISMATCH") << "\n";
        }
        std::cout << "results: " << csv.path << "\n";
    }

    report_drift(sentinel_before, sentinel(sentinel_fn));
    std::cout << "results in " << args.out_dir << "/\n";
    return 0;
}
