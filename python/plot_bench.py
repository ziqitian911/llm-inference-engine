"""Turn the latest benchmark CSVs into plots and a markdown report.

    python python/plot_bench.py                    # reads bench/results, writes bench/plots + bench/REPORT.md
    python python/plot_bench.py --results DIR --out DIR

Needs numpy and matplotlib. For every kind of result it takes the newest CSV
(file names start with a sortable timestamp). Besides plotting, it fits the
theoretical cost models and checks them against independent measurements:

    no-cache step(L) = a + b*L + c*L^2
    kv-cache step(L) = a + b*L
    sum of the kv-cache fit over every step  vs  the measured full generation time
"""

import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference categorical palette (light mode), fixed order
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "font.size": 10,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def latest(results, prefix):
    files = sorted(glob.glob(os.path.join(results, prefix + "_*.csv")))
    return files[-1] if files else None


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def env_line(row):
    return f"{row['cpu']} · commit {row['commit']} ({row['dirty']}) · {row['build_type']} · {row['power']} · {row['timestamp']}"


def fit(x, y, degree):
    """Least-squares polynomial fit (no numpy.polyfit warnings on tiny data); returns coefs, R^2."""
    X = np.vstack([x**d for d in range(degree + 1)]).T
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return coef, (1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0


def poly(coef, x):
    return sum(c * x**d for d, c in enumerate(coef))


# --------------------------------------------------------------------------- KV cache


def kv_report(results, plots, md):
    head_path = latest(results, "kv_headline")
    step_path = latest(results, "kv_step")
    gen_path = latest(results, "kv_generation")
    if not (head_path or step_path or gen_path):
        return

    md.append("## KV cache\n")

    by_n = {}
    if head_path:
        # one run per generation length (--tokens N): keep the newest file for each N
        for path in sorted(glob.glob(os.path.join(results, "kv_headline_*.csv"))):
            rows = read_csv(path)
            by_n[int(rows[0]["new_tokens"])] = (path, rows)
        md.append('### "Hello, world!" + N greedy tokens, end to end\n')
        md.append("| N | mode | median s | p10 – p90 s | runs | tokens/s | correct | speedup |")
        md.append("|---:|---|---:|---:|---:|---:|:---:|---:|")
        for n in sorted(by_n):
            path, rows = by_n[n]
            med = {r["mode"]: float(r["t_median_s"]) for r in rows}
            speedup = med["no-cache"] / med["kv-cache"] if "no-cache" in med and "kv-cache" in med else None
            for r in rows:
                sp = f"**{speedup:.1f}×**" if speedup and r["mode"] == "kv-cache" else ""
                md.append(
                    f"| {n} | {r['mode']} | {float(r['t_median_s']):.3f} | {float(r['t_p10_s']):.3f} – "
                    f"{float(r['t_p90_s']):.3f} | {r['n']} | {float(r['tokens_per_s_median']):.1f} | {r['correct']} | {sp} |"
                )
        md.append("\nSources: " + ", ".join(f"`{os.path.basename(p)}`" for p, _ in by_n.values()))
        md.append(f"— {env_line(by_n[max(by_n)][1][0])}\n")

    cache_fit = nocache_fit = None
    if step_path:
        rows = read_csv(step_path)
        md.append(f"### Single-step latency vs context length L\n\nSource: `{os.path.basename(step_path)}`\n")
        data = {}
        for r in rows:
            data.setdefault(r["mode"], []).append(r)
        md.append("| L | no-cache median ms | kv-cache median ms | kv-cache forward / lm_head ms | speedup | same next token |")
        md.append("|---:|---:|---:|---:|---:|:---:|")
        by_L = {}
        for mode, rs in data.items():
            for r in rs:
                by_L.setdefault(int(r["L"]), {})[mode] = r
        for L in sorted(by_L):
            nc, kc = by_L[L].get("no-cache"), by_L[L].get("kv-cache")
            if not (nc and kc):
                continue
            md.append(
                f"| {L} | {float(nc['t_median_ms']):.2f} | {float(kc['t_median_ms']):.2f} | "
                f"{float(kc['forward_median_ms']):.2f} / {float(kc['lm_head_median_ms']):.2f} | "
                f"{float(nc['t_median_ms']) / float(kc['t_median_ms']):.1f}× | {kc['correct']} |"
            )

        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        md.append("\n**Model fit** (least squares on the medians):\n")
        for mode, color, degree in (("no-cache", C2, 2), ("kv-cache", C1, 1)):
            rs = sorted(data.get(mode, []), key=lambda r: int(r["L"]))
            if not rs:
                continue
            L = np.array([float(r["L"]) for r in rs])
            med = np.array([float(r["t_median_ms"]) for r in rs])
            lo = med - np.array([float(r["t_p10_ms"]) for r in rs])
            hi = np.array([float(r["t_p90_ms"]) for r in rs]) - med
            ax.errorbar(L, med, yerr=[lo, hi], fmt="o", color=color, capsize=3, label=f"{mode} (median, p10–p90)")
            if len(L) > degree + 1:
                coef, r2 = fit(L, med, degree)
                xs = np.linspace(L.min(), L.max(), 200)
                ax.plot(xs, poly(coef, xs), "--", color=color, linewidth=1.2, label=f"{mode} fit, R² = {r2:.4f}")
                terms = " + ".join(f"{c:.4g}·L^{d}" if d else f"{c:.4g}" for d, c in enumerate(coef))
                md.append(f"- {mode}: t(L) ≈ {terms} ms, R² = {r2:.4f}")
                if mode == "kv-cache":
                    cache_fit = coef
                else:
                    nocache_fit = coef
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("context length L (tokens already in the sequence)")
        ax.set_ylabel("time to produce the next token (ms)")
        ax.set_title("One decode step: recompute everything vs KV cache")
        ax.legend(loc="upper left")
        out = os.path.join(plots, "kv_step_latency.png")
        fig.savefig(out)
        plt.close(fig)
        md.append(f"\n![step latency]({os.path.relpath(out, os.path.dirname(plots))})\n")

    if gen_path:
        rows = read_csv(gen_path)
        md.append(f"### Full generation to the context limit (KV cache)\n\nSource: `{os.path.basename(gen_path)}`\n")
        step = np.array([int(r["step"]) for r in rows])
        ctx = np.array([int(r["context_len"]) for r in rows])
        fwd = np.array([float(r["forward_ms"]) for r in rows])
        lmh = np.array([float(r["lm_head_ms"]) for r in rows])
        tot = np.array([float(r["total_ms"]) for r in rows])
        decode = step > 0
        total_s = tot.sum() / 1e3
        n = len(rows)
        md.append(f"- {n} new tokens, total **{total_s:.2f} s**, **{n / total_s:.1f} tokens/s**, time to first token {tot[0]:.1f} ms")
        md.append(
            f"- decode step median: forward {np.median(fwd[decode]):.2f} ms + lm_head {np.median(lmh[decode]):.2f} ms"
            f" (lm_head = {np.median(lmh[decode]) / np.median(tot[decode]) * 100:.0f} % of a step)"
        )
        if cache_fit is not None:
            # independent check: does the single-step model predict the full run?
            predicted = poly(cache_fit, ctx[decode].astype(float)).sum() / 1e3 + tot[0] / 1e3
            md.append(
                f"- cross-check: the kv-cache step model predicts {predicted:.2f} s for this run, measured {total_s:.2f} s"
                f" ({(predicted - total_s) / total_s * 100:+.1f} %)"
            )

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(ctx[decode], tot[decode], color=C1, linewidth=1, label="whole step")
        ax.plot(ctx[decode], fwd[decode], color=C2, linewidth=1, label="forward (12 blocks)")
        ax.plot(ctx[decode], lmh[decode], color=C3, linewidth=1, label="lm_head")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("context length (tokens)")
        ax.set_ylabel("ms per decode step")
        ax.set_title("Decode step time with KV cache, up to the context limit")
        ax.legend(loc="upper left")
        out = os.path.join(plots, "kv_generation.png")
        fig.savefig(out)
        plt.close(fig)
        md.append(f"\n![generation]({os.path.relpath(out, os.path.dirname(plots))})\n")

    # ---- total time to generate N tokens: only over the range no-cache was actually measured
    if by_n and gen_path:
        n_max = max(by_n)
        steps = [float(r["total_ms"]) for r in read_csv(gen_path)]
        if len(steps) >= n_max:
            prompt = int(by_n[n_max][1][0]["prompt_tokens"])
            ns = np.arange(1, n_max + 1)
            cache_total = np.cumsum(steps[:n_max]) / 1e3  # measured: every step of the full run

            fig, ax = plt.subplots(figsize=(7.5, 4.4))
            ax.plot(ns, cache_total, color=C1, label="kv-cache (measured, every step)")
            if nocache_fit is not None:
                # step i sees prompt + i tokens; sum the single-step model over the steps
                L = prompt + np.arange(n_max)
                model = np.cumsum(poly(nocache_fit, L.astype(float))) / 1e3
                ax.plot(ns, model, "--", color=C2, linewidth=1.2, label="no-cache (model from single-step fit)")
            for n, (_, rows) in sorted(by_n.items()):
                for r in rows:
                    color = C2 if r["mode"] == "no-cache" else C1
                    med = float(r["t_median_s"])
                    err = [[med - float(r["t_p10_s"])], [float(r["t_p90_s"]) - med]]
                    ax.errorbar([n], [med], yerr=err, fmt="o", color=color, capsize=3, zorder=3)
                nc = next((float(r["t_median_s"]) for r in rows if r["mode"] == "no-cache"), None)
                kc = next((float(r["t_median_s"]) for r in rows if r["mode"] == "kv-cache"), None)
                if nc and kc:
                    ax.annotate(f"{nc / kc:.1f}×", (n, nc), textcoords="offset points", xytext=(-8, 8),
                                ha="right", color=INK, fontsize=9)
            ax.plot([], [], "o", color=INK2, label="end-to-end runs (median, p10–p90)")
            ax.set_xlim(0, n_max * 1.05)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("tokens generated after the 4-token prompt")
            ax.set_ylabel("total time (s)")
            ax.set_title("Total generation time: no cache vs KV cache")
            ax.legend(loc="upper left")
            out = os.path.join(plots, "kv_total_time.png")
            fig.savefig(out)
            plt.close(fig)
            md.append("### Total generation time vs length\n")
            md.append(f"Only up to N = {n_max}, the longest no-cache run actually measured. Dots are end-to-end "
                      "runs; the kv-cache line sums the measured steps of the full run; the dashed line is the "
                      "single-step model, drawn only between measured points (no extrapolation).\n")
            md.append(f"![total time]({os.path.relpath(out, os.path.dirname(plots))})\n")


# --------------------------------------------------------------------------- GEMM + roofline


def roofline_ceilings(results):
    path = latest(results, "roofline")
    if not path:
        return None, None
    rows = read_csv(path)
    ceil = {}
    for r in rows:
        ceil[(r["kernel"], int(r["threads"]))] = float(r["best"])
    return ceil, path


def gemm_report(results, plots, md):
    ceil, roof_path = roofline_ceilings(results)
    gemm_path = latest(results, "gemm")

    if roof_path:
        rows = read_csv(roof_path)
        md.append("## Machine ceilings (roofline)\n")
        md.append(f"Source: `{os.path.basename(roof_path)}` — {env_line(rows[0])}\n")
        md.append("Best of all runs (STREAM convention). read/copy/triad in GB/s, fma in GFLOPS.\n")
        threads = sorted({int(r["threads"]) for r in rows})
        kernels = ["read", "copy", "triad", "fma"]
        md.append("| threads | " + " | ".join(kernels) + " |")
        md.append("|---:|" + "---:|" * len(kernels))
        for t in threads:
            md.append(f"| {t} | " + " | ".join(f"{ceil.get((k, t), float('nan')):.1f}" for k in kernels) + " |")
        md.append("")

    if not gemm_path:
        return
    rows = read_csv(gemm_path)
    md.append("## GEMM\n")
    md.append(f"Source: `{os.path.basename(gemm_path)}` — {env_line(rows[0])}\n")
    wrong = [r for r in rows if r["correct"] != "yes"]
    md.append(f"Correctness: {len(rows) - len(wrong)}/{len(rows)} configurations passed the spot check.\n")

    # ---- part 1: square
    sq = [r for r in rows if r["part"] == "square"]
    if sq:
        modes = list(dict.fromkeys(r["mode"] for r in sq))
        sizes = sorted({int(r["M"]) for r in sq})
        md.append("### Square matrices (GFLOPS, median)\n")
        md.append("| N | " + " | ".join(modes) + " |")
        md.append("|---:|" + "---:|" * len(modes))
        cell = {(int(r["M"]), r["mode"]): float(r["gflops_median"]) for r in sq}
        for n in sizes:
            md.append(f"| {n} | " + " | ".join(f"{cell.get((n, m), float('nan')):.1f}" for m in modes) + " |")

        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for m, color in zip(modes, (C1, C2, C3, C4, C5)):
            ys = [cell.get((n, m), np.nan) for n in sizes]
            ax.plot(sizes, ys, "o-", color=color, label=m)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlabel("N (matrices are N × N)")
        ax.set_ylabel("GFLOPS (median)")
        ax.set_title("Square GEMM, one step at a time")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        out = os.path.join(plots, "gemm_square.png")
        fig.savefig(out)
        plt.close(fig)
        md.append(f"\n![square]({os.path.relpath(out, os.path.dirname(plots))})\n")

    # ---- part 2: GPT-2 shapes, T sweep (cold weights = what inference sees)
    gp = [r for r in rows if r["part"] == "gpt2"]
    if not gp:
        return
    shapes = list(dict.fromkeys(r["shape"] for r in gp))
    fig, axes = plt.subplots(1, len(shapes), figsize=(3.0 * len(shapes), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sh in zip(axes, shapes):
        for mode, color in (("reorder", C1), ("threadedpool", C2)):
            rs = sorted(
                (r for r in gp if r["shape"] == sh and r["mode"] == mode and r["weights"] == "cold"),
                key=lambda r: int(r["M"]),
            )
            if rs:
                ax.plot([int(r["M"]) for r in rs], [float(r["gflops_median"]) for r in rs], "o-", color=color,
                        markersize=4, label=mode)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(sh, fontsize=10)
        ax.set_xlabel("T (tokens)")
    axes[0].set_ylabel("GFLOPS (median, cold weights)")
    axes[0].legend(loc="upper left")
    fig.suptitle("GPT-2 small linear layers: GFLOPS vs tokens per pass", color=INK, fontweight="bold")
    out = os.path.join(plots, "gemm_gpt2_sweep.png")
    fig.savefig(out)
    plt.close(fig)
    md.append(f"### GPT-2 shapes, sweeping T\n\n![sweep]({os.path.relpath(out, os.path.dirname(plots))})\n")

    # T = 1 table: the decode case, compared with the bandwidth ceiling
    md.append("**Decode (T = 1), cold weights** — achieved bandwidth vs the measured single-thread `read` ceiling:\n")
    md.append("| shape | mode | median ms | GB/s | % of 1-thread read | % of all-thread read |")
    md.append("|---|---|---:|---:|---:|---:|")
    bw1 = ceil.get(("read", 1)) if ceil else None
    bwN = max((v for (k, _), v in ceil.items() if k == "read"), default=None) if ceil else None
    for r in gp:
        if int(r["M"]) == 1 and r["weights"] == "cold":
            gbs = float(r["gbs_median"])
            p1 = f"{gbs / bw1 * 100:.0f} %" if bw1 else "–"
            pN = f"{gbs / bwN * 100:.0f} %" if bwN else "–"
            md.append(f"| {r['shape']} | {r['mode']} | {float(r['t_median_ms']):.3f} | {gbs:.1f} | {p1} | {pN} |")
    md.append("")

    # hot vs cold where both exist
    pairs = {}
    for r in gp:
        pairs.setdefault((r["shape"], int(r["M"]), r["mode"]), {})[r["weights"]] = float(r["t_median_ms"])
    hc = [(k, v) for k, v in pairs.items() if "hot" in v and "cold" in v and k[1] == 1]
    if hc:
        md.append("**Hot vs cold weights at T = 1** (hot = same weights every call, may sit in cache):\n")
        md.append("| shape | mode | cold ms | hot ms | cold / hot |")
        md.append("|---|---|---:|---:|---:|")
        for (sh, _, mode), v in hc:
            md.append(f"| {sh} | {mode} | {v['cold']:.3f} | {v['hot']:.3f} | {v['cold'] / v['hot']:.2f} |")
        md.append("")

    # ---- roofline plot
    if ceil:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ai = np.logspace(-1, 3, 200)
        t_max = max(t for (k, t) in ceil if k == "fma")
        for threads, style, name in ((1, "-", "1 thread"), (t_max, "--", f"{t_max} threads")):
            bw, peak = ceil.get(("read", threads)), ceil.get(("fma", threads))
            if bw and peak:
                ax.plot(ai, np.minimum(bw * ai, peak), style, color=INK2, linewidth=1.2, label=f"ceiling, {name}")
        for mode, color, marker in (("reorder", C1, "o"), ("threadedpool", C2, "s"), ("engine-lm_head", C3, "D")):
            rs = [r for r in gp if r["mode"] == mode and r["weights"] == "cold"]
            if rs:
                ax.scatter([float(r["intensity"]) for r in rs], [float(r["gflops_median"]) for r in rs],
                           color=color, marker=marker, s=28, edgecolors=SURFACE, linewidths=1, label=mode, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("arithmetic intensity (FLOPs per byte, each matrix moved once)")
        ax.set_ylabel("GFLOPS (median)")
        ax.set_title("Roofline: GPT-2 linear layers, cold weights")
        ax.legend(loc="upper left", fontsize=9)
        out = os.path.join(plots, "gemm_roofline.png")
        fig.savefig(out)
        plt.close(fig)
        md.append(f"### Roofline\n\n![roofline]({os.path.relpath(out, os.path.dirname(plots))})\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="bench/results")
    p.add_argument("--out", default="bench/plots")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    md = ["# Benchmark report\n", "Generated by `python/plot_bench.py` from the newest CSVs in "
          f"`{a.results}/`. Medians unless stated; every CSV keeps the raw samples.\n"]
    gemm_report(a.results, a.out, md)
    kv_report(a.results, a.out, md)

    report = os.path.join(os.path.dirname(os.path.abspath(a.out)), "REPORT.md")
    with open(report, "w") as f:
        f.write("\n".join(md) + "\n")
    print("plots  ->", a.out)
    print("report ->", report)


if __name__ == "__main__":
    main()
