"""Toy weight-shared loop model on synthetic data.

This is a toy illustration only. It is a tiny stand-in for a loop
(recurrent depth) transformer: one shared block is applied repeatedly to a
hidden state, and a fixed readout turns the state into a next-token
distribution. All weights and contexts are random and synthetic.

Inspired by Yang et al., Speculative Loop: An Empirical Analysis of Draft
Depth for Loop Transformers (arXiv:2612.00989). The model, sizes and
constants here are the toy's own choices.

Standard library only, so it runs on any Python 3 without extra packages.
All randomness comes from seeded random.Random instances.
"""

import math
from bisect import bisect_right
from itertools import accumulate
from operator import mul

import random


def _matvec(M, v):
    """Matrix (list of rows) times vector (list)."""
    return [sum(map(mul, row, v)) for row in M]


def _random_orthogonal(n, rng):
    """Random n x n orthogonal matrix via Gram-Schmidt on Gaussian vectors.

    Returns a list of n orthonormal rows. Each vector is orthogonalized
    twice against the basis built so far, for numerical stability.
    """
    basis = []
    while len(basis) < n:
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        for _ in range(2):
            for b in basis:
                dot = sum(map(mul, v, b))
                v = [vi - dot * bi for vi, bi in zip(v, b)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 1e-8:
            basis.append([x / norm for x in v])
    return basis


def make_toy_loop(hidden=32, vocab=64, rho=0.8, readout_scale=4.0, seed=0):
    """Create random weights for a contractive shared block and a readout.

    The block is s_i = tanh(W s_{i-1} + U e). W is an orthogonal matrix
    scaled by rho < 1, and tanh is 1-Lipschitz, so each iteration is a
    contraction with factor rho. The state therefore approaches a fixed
    point, and shallow depths give an approximation of the deepest state.
    """
    rng = random.Random(seed)
    q_rows = _random_orthogonal(hidden, rng)
    W = [[rho * x for x in row] for row in q_rows]
    u_scale = 1.0 / math.sqrt(hidden)
    U = [[rng.gauss(0.0, 1.0) * u_scale for _ in range(hidden)]
         for _ in range(hidden)]
    v_scale = readout_scale / math.sqrt(hidden)
    V = [[rng.gauss(0.0, 1.0) * v_scale for _ in range(hidden)]
         for _ in range(vocab)]
    return {"W": W, "U": U, "V": V}


def softmax(z):
    """Softmax of a list, with max subtraction for stability."""
    m = max(z)
    e = [math.exp(x - m) for x in z]
    total = sum(e)
    return [x / total for x in e]


def readout_by_depth(model, context, depths):
    """Run the shared block on one context and read out at each requested depth.

    context: list of length hidden (a synthetic input embedding).
    Returns a dict mapping depth to a probability list of length vocab.
    The same readout weights are used at every depth (no extra training).
    """
    W, U, V = model["W"], model["U"], model["V"]
    tanh = math.tanh
    inj = _matvec(U, context)
    s = [0.0] * len(inj)
    wanted = set(int(d) for d in depths)
    out = {}
    for i in range(1, max(wanted) + 1):
        s = [tanh(a + b) for a, b in zip(_matvec(W, s), inj)]
        if i in wanted:
            out[i] = softmax(_matvec(V, s))
    return out


def acceptance_prob(p, q):
    """Probability that a token drawn from q is accepted against target p.

    For speculative sampling this equals sum_x min(p(x), q(x)), which is
    one minus the total variation distance between p and q.
    """
    return sum(map(min, p, q))


def expected_emitted_curve(alpha_pool, kmax, rounds, rng):
    """Expected tokens emitted per verification round, for windows 1..kmax.

    Each round draws kmax positions with per-position acceptance
    probabilities sampled from alpha_pool. With window k, the expected
    number of accepted drafts is the sum over j <= k of the product of the
    first j acceptance probabilities, plus one token from the target pass.
    Positions are treated as independent, which is a toy simplification.
    Returns a list of length kmax (index k-1 holds window k).
    """
    n = len(alpha_pool)
    totals = [0.0] * kmax
    randrange = rng.randrange
    for _ in range(rounds):
        prod = 1.0
        run = 0.0
        for j in range(kmax):
            prod *= alpha_pool[randrange(n)]
            run += prod
            totals[j] += run
    return [1.0 + t / rounds for t in totals]


def _draw(cum, rng):
    """Draw an index from cumulative weights cum."""
    i = bisect_right(cum, rng.random() * cum[-1])
    return min(i, len(cum) - 1)


def speculative_sample_check(p, q, n, rng):
    """Run accept and resample sampling for one context and measure the output.

    Draw z from q, accept with probability min(1, p(z)/q(z)), otherwise
    resample from the normalized residual max(p - q, 0). Returns the total
    variation distance between the empirical output frequencies and p, the
    same distance when sampling q alone, and the empirical acceptance rate.
    """
    vocab = len(p)
    cum_q = list(accumulate(q))
    resid = [max(a - b, 0.0) for a, b in zip(p, q)]
    cum_r = list(accumulate(resid)) if sum(resid) > 0 else None
    counts_out = [0] * vocab
    counts_draft = [0] * vocab
    n_acc = 0
    for _ in range(n):
        z = _draw(cum_q, rng)
        counts_draft[z] += 1
        if rng.random() < min(1.0, p[z] / q[z]) or cum_r is None:
            counts_out[z] += 1
            n_acc += 1
        else:
            counts_out[_draw(cum_r, rng)] += 1
    tv_out = 0.5 * sum(abs(c / n - pi) for c, pi in zip(counts_out, p))
    tv_draft = 0.5 * sum(abs(c / n - pi) for c, pi in zip(counts_draft, p))
    return float(tv_out), float(tv_draft), n_acc / n
