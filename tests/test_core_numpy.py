"""Checks the fusion rule and metrics without torch:  python -I tests/test_core_numpy.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_metrics import c_index, integrated_brier, make_bins, risk_coverage  # noqa: E402


def op(ep, en):
    S = ep + en + 2
    return ep / S, en / S, 2 / S


def ds(o1, o2):
    b1, d1, u1 = o1; b2, d2, u2 = o2
    C = b1 * d2 + d1 * b2
    k = 1 - C
    return (b1 * b2 + b1 * u2 + b2 * u1) / k, (d1 * d2 + d1 * u2 + d2 * u1) / k, u1 * u2 / k


rng = np.random.default_rng(0)
# 1) opinions sum to 1, fusion preserves it
for _ in range(1000):
    a, b = op(*rng.gamma(2, 3, 2)), op(*rng.gamma(2, 3, 2))
    f = ds(a, b)
    assert abs(sum(f) - 1) < 1e-9
# 2) vacuous opinion is the identity (missing modality)
a = op(5.0, 1.0)
f = ds(a, (0.0, 0.0, 1.0))
assert np.allclose(f, a)
# 3) two agreeing confident sources -> lower uncertainty than either
f = ds(op(8, 1), op(6, 1))
assert f[2] < min(op(8, 1)[2], op(6, 1)[2]) and f[0] > 0.8
# 4) confident source dominates a vague one
f = ds(op(20, 0), op(0.3, 0.5))
assert f[0] > 0.85
print("fusion rule OK")

# metrics
n = 300
risk = rng.normal(size=n)
t = rng.exponential(np.exp(-risk) * 500)
c = rng.exponential(800, n)
time, event = np.minimum(t, c), (t <= c).astype(int)
ci = c_index(time, event, risk)
assert 0.65 < ci < 0.85, ci
assert abs(c_index(time, event, rng.normal(size=n)) - 0.5) < 0.08
edges, idx = make_bins(time, event, 6)
assert idx.min() == 0 and idx.max() == 5
S_true = np.exp(-np.outer(np.exp(risk) / 500, edges[1:]))
S_null = np.tile(np.linspace(0.9, 0.2, 6), (n, 1))
ib_t, ib_n = integrated_brier(time, event, S_true, edges), integrated_brier(time, event, S_null, edges)
assert ib_t < ib_n, (ib_t, ib_n)
unc = np.abs(rng.normal(size=n))
rc = risk_coverage(time, event, risk, unc)
print(f"C-index true={ci:.3f}  IBS true={ib_t:.3f} null={ib_n:.3f}  risk-coverage={ {k: round(v,3) for k,v in rc.items()} }")
print("metrics OK")
