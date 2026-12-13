"""Entry point: draft depth sweep for a toy loop model on synthetic data.

This is a toy illustration only. It does not reproduce or test any published
result. It shows, inside one small synthetic model, how draft depth and draft
window interact under a simple cost model of self-speculative decoding.

Inspired by Yang et al., Speculative Loop: An Empirical Analysis of Draft
Depth for Loop Transformers (arXiv:2612.00989).

Run:  python3 src/run_demo.py
No packages are required; all computation uses the standard library. If
matplotlib is installed it draws the figure, otherwise a built-in PNG
writer does. results.json is the same either way.
Outputs go to results/ under the repo root, whatever the current directory.
"""

import json
import os
import random
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

sys.path.insert(0, SRC_DIR)
from toy_loop import (  # noqa: E402
    make_toy_loop,
    readout_by_depth,
    acceptance_prob,
    expected_emitted_curve,
    speculative_sample_check,
)
import plain_figure  # noqa: E402

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# Toy settings. All of these are the toy's own choices.
T = 32                 # target (full) loop depth
C = 4.0                # fixed per-pass overhead (embedding plus readout), in block units
BETA = 0.05            # extra verification cost per additional window position
DEPTHS = [1, 2, 3, 4, 6, 8, 12, 16, 24]
KMAX = 10              # largest draft window in the sweep
N_CTX = 4000           # synthetic contexts
ROUNDS = 20000         # Monte Carlo verification rounds
PLOT_WINDOWS = [2, 4, 8]
CHECK_DEPTH = 2        # draft depth used in the sampler check
CHECK_SAMPLES = 200000


def speedup(tau, d, k):
    """Toy speedup over plain full-depth decoding.

    Plain decoding costs (T + C) units per token. One speculative round costs
    k drafts at (d + C) each, plus one batched full-depth verification whose
    cost grows mildly with the window, (T + C) * (1 + BETA * k). The round
    emits tau tokens on average.
    """
    base = T + C
    round_cost = k * (d + C) + base * (1.0 + BETA * k)
    return tau * base / round_cost


def main():
    rng = random.Random(1234)
    model = make_toy_loop(seed=0)
    hidden = len(model["W"])
    contexts = [[rng.gauss(0.0, 1.0) for _ in range(hidden)]
                for _ in range(N_CTX)]

    # Per-context acceptance probability for every draft depth.
    alphas = {d: [] for d in DEPTHS}
    check_p = check_q = None
    for n, e in enumerate(contexts):
        dists = readout_by_depth(model, e, DEPTHS + [T])
        p = dists[T]
        for d in DEPTHS:
            alphas[d].append(acceptance_prob(p, dists[d]))
        if n == 0:
            check_p, check_q = p, dists[CHECK_DEPTH]

    alpha_mean = {}
    tau = {}
    spd = {}
    for d in DEPTHS:
        alpha_mean[d] = sum(alphas[d]) / len(alphas[d])
        tau[d] = expected_emitted_curve(alphas[d], KMAX, ROUNDS, rng)
        spd[d] = [speedup(tau[d][k - 1], d, k) for k in range(1, KMAX + 1)]

    # Best configuration over the toy grid.
    best_speedup, best_d, best_k = max(
        (spd[d][k - 1], d, k) for d in DEPTHS for k in range(1, KMAX + 1)
    )

    # Check that accept and resample keeps the target distribution (one context).
    tv_out, tv_draft, acc_rate = speculative_sample_check(
        check_p, check_q, CHECK_SAMPLES, rng
    )

    # Plain-text summary.
    print("Toy loop model, synthetic data. Target depth T = %d." % T)
    print("Mean acceptance probability by draft depth:")
    for d in DEPTHS:
        print("  depth %2d  alpha %.3f" % (d, alpha_mean[d]))
    print("Window 6:")
    for d in DEPTHS:
        print("  depth %2d  tokens per round %.2f  toy speedup %.3f"
              % (d, tau[d][5], spd[d][5]))
    print("Best on grid: depth %d, window %d, toy speedup %.3f"
          % (best_d, best_k, best_speedup))
    print("Sampler check (one context, depth %d draft, %d samples):"
          % (CHECK_DEPTH, CHECK_SAMPLES))
    print("  TV(output, target) %.4f  TV(draft only, target) %.4f  accept rate %.3f"
          % (tv_out, tv_draft, acc_rate))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {
        "alpha_d2": round(alpha_mean[2], 4),
        "alpha_d8": round(alpha_mean[8], 4),
        "tau_d4_k6": round(float(tau[4][5]), 3),
        "tau_d8_k6": round(float(tau[8][5]), 3),
        "speedup_d4_k6": round(float(spd[4][5]), 3),
        "speedup_d8_k6": round(float(spd[8][5]), 3),
        "best_depth": int(best_d),
        "best_window": int(best_k),
        "best_speedup": round(float(best_speedup), 3),
        "sampler_tv_check": round(tv_out, 4),
        "target_depth": T,
        "verify_beta": BETA,
    }
    results_path = os.path.join(RESULTS_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    figure_path = os.path.join(RESULTS_DIR, "figure.png")
    if plt is not None:
        make_figure_mpl(tau, spd, figure_path)
        how = "matplotlib"
    else:
        make_figure_plain(tau, spd, figure_path)
        how = "built-in PNG writer (matplotlib not installed)"
    print("Wrote %s and %s (figure via %s)" % (results_path, figure_path, how))


def make_figure_mpl(tau, spd, path):
    """Two black and white panels: tokens per round and toy speedup vs depth."""
    styles = [("o", "-"), ("s", "--"), ("^", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2))
    for (marker, ls), k in zip(styles, PLOT_WINDOWS):
        y_tau = [tau[d][k - 1] for d in DEPTHS]
        y_spd = [spd[d][k - 1] for d in DEPTHS]
        axes[0].plot(DEPTHS, y_tau, color="black", marker=marker, linestyle=ls,
                     label="window %d" % k)
        axes[1].plot(DEPTHS, y_spd, color="black", marker=marker, linestyle=ls,
                     label="window %d" % k)
    axes[1].axhline(1.0, color="gray", linewidth=0.8)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(DEPTHS)
        ax.set_xticklabels([str(d) for d in DEPTHS])
        ax.set_xlabel("draft depth (loop iterations)")
        ax.grid(True, color="0.85", linewidth=0.5)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("expected tokens emitted per round")
    axes[1].set_ylabel("toy speedup vs full-depth decoding")
    axes[0].set_title("Proposals retained", fontsize=10)
    axes[1].set_title("Toy cost model speedup", fontsize=10)
    fig.suptitle("Toy loop model on synthetic data (target depth %d)" % T,
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure_plain(tau, spd, path):
    """Same two panels, drawn with the standard-library PNG writer."""
    styles = [("o", None), ("s", (10, 6)), ("^", (2, 4))]
    left = [[tau[d][k - 1] for d in DEPTHS] for k in PLOT_WINDOWS]
    right = [[spd[d][k - 1] for d in DEPTHS] for k in PLOT_WINDOWS]
    plain_figure.save_two_panel_png(
        path, DEPTHS, left, right, styles,
        labels=["WINDOW %d" % k for k in PLOT_WINDOWS],
        suptitle="TOY LOOP MODEL ON SYNTHETIC DATA (TARGET DEPTH %d)" % T,
        left_title="TOKENS EMITTED PER ROUND",
        right_title="SPEEDUP VS FULL-DEPTH DECODING",
        xlabel="DRAFT DEPTH (LOOP ITERATIONS)",
        right_hline=1.0,
    )


if __name__ == "__main__":
    main()
