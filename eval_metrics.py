"""Survival, calibration and uncertainty metrics (numpy only)."""
import numpy as np


def c_index(time, event, risk):
    """Harrell's C. Higher risk should mean shorter time."""
    time, event, risk = map(np.asarray, (time, event, risk))
    num = den = 0.0
    for i in np.where(event == 1)[0]:
        comp = time > time[i]
        den += comp.sum()
        num += (risk[i] > risk[comp]).sum() + 0.5 * (risk[i] == risk[comp]).sum()
    return num / den if den else np.nan


def km(time, event):
    """Kaplan-Meier -> (unique_times, survival)."""
    t = np.unique(time[event == 1])
    s, out = 1.0, []
    for tt in t:
        n = (time >= tt).sum()
        d = ((time == tt) & (event == 1)).sum()
        s *= 1 - d / n
        out.append(s)
    return t, np.array(out)


def _step(t_grid, s_vals, t):
    idx = np.searchsorted(t_grid, t, side="right") - 1
    return np.where(idx < 0, 1.0, s_vals[np.clip(idx, 0, None)])


def integrated_brier(time, event, surv, bin_edges, train_time=None, train_event=None):
    """
    IPCW integrated Brier score. surv: (N,K) predicted S at bin_edges[1:].
    Censoring distribution estimated by KM on (train or test) data.
    """
    time, event = np.asarray(time, float), np.asarray(event, int)
    tt = time if train_time is None else np.asarray(train_time, float)
    te = event if train_event is None else np.asarray(train_event, int)
    gt, gs = km(tt, 1 - te)
    G = lambda x: np.clip(_step(gt, gs, x), 1e-3, None)  # noqa: E731
    ts = np.asarray(bin_edges[1:], float)
    ts_eval = ts[ts < np.percentile(time, 90)]
    bs = []
    for k, t in enumerate(ts_eval):
        s = surv[:, k]
        died = (time <= t) & (event == 1)
        alive = time > t
        b = (died * s ** 2 / G(time) + alive * (1 - s) ** 2 / G(t)).mean()
        bs.append(b)
    if len(bs) < 2:
        return float(np.mean(bs)) if bs else np.nan
    trap = getattr(np, 'trapezoid', None) or np.trapz
    return float(trap(bs, ts_eval) / (ts_eval[-1] - ts_eval[0]))


def risk_coverage(time, event, risk, unc, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """C-index on the most confident fraction of patients (selective prediction)."""
    order = np.argsort(unc)
    out = {}
    for c in coverages:
        keep = order[: max(5, int(round(c * len(order))))]
        out[c] = c_index(time[keep], event[keep], risk[keep])
    return out


def ece_binary(p, y, n_bins=10):
    p, y = np.asarray(p), np.asarray(y)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))


def make_bins(time, event, k):
    """Quantile bin edges on event times (common choice for discrete-time models)."""
    q = np.quantile(time[event == 1], np.linspace(0, 1, k + 1)[1:-1])
    edges = np.concatenate([[0], q, [time.max() + 1]])
    idx = np.clip(np.searchsorted(edges, time, side="right") - 1, 0, k - 1)
    return edges, idx
