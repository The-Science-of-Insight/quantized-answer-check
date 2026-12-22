"""Benchmark case for flip_audit: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import quantized_answer_check as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    gold = rng.integers(0, 4, n)
    ref = np.where(rng.random(n) < 0.8, gold, rng.integers(0, 4, n))
    cand = np.where(rng.random(n) < 0.95, ref, rng.integers(0, 4, n))
    return lambda: tool.audit(ref, cand, gold=gold, boot=100)
