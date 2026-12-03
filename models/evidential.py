"""
Evidential discrete-time survival + uncertainty-guided (Dempster-Shafer) fusion.

Time is split into K intervals. For interval k each modality m predicts evidence
(e+_k, e-_k) >= 0 for "event happens in k | alive at start of k" vs "survives k".
That gives a Beta(alpha=e+ +1, beta=e- +1) over the discrete hazard h_k and a
subjective-logic opinion:
        b = e+/S   d = e-/S   u = 2/S     (S = alpha + beta,  b + d + u = 1)
Opinions from different modalities are combined per interval with the reduced
Dempster rule (as in Trusted Multi-view Classification, Han et al. 2021/2022):
        C = b1 d2 + d1 b2
        b = (b1 b2 + b1 u2 + b2 u1) / (1 - C)
        d = (d1 d2 + d1 u2 + d2 u1) / (1 - C)
        u = (u1 u2) / (1 - C)
A modality that is missing for a patient is a vacuous opinion (b=d=0, u=1), which is
the identity of the rule. So missing PET or RNA-seq needs no imputation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialSurvHead(nn.Module):
    def __init__(self, in_dim, n_bins):
        super().__init__()
        self.fc = nn.Linear(in_dim, 2 * n_bins)
        self.n_bins = n_bins

    def forward(self, z):
        e = F.softplus(self.fc(z)).view(-1, self.n_bins, 2)
        return e[..., 0], e[..., 1]  # e_pos (event), e_neg (survive)


def to_opinion(e_pos, e_neg):
    S = e_pos + e_neg + 2.0
    return e_pos / S, e_neg / S, 2.0 / S


def from_opinion(b, d, u, eps=1e-8):
    S = 2.0 / u.clamp_min(eps)
    return b * S, d * S  # evidence


def ds_combine(op1, op2, eps=1e-8):
    b1, d1, u1 = op1
    b2, d2, u2 = op2
    C = b1 * d2 + d1 * b2
    k = (1.0 - C).clamp_min(eps)
    return ((b1 * b2 + b1 * u2 + b2 * u1) / k,
            (d1 * d2 + d1 * u2 + d2 * u1) / k,
            (u1 * u2) / k)


def discount(op, r):
    """Subjective-logic trust discounting: scale belief/disbelief by trust r in [0,1];
    the removed mass becomes uncertainty (r=1: unchanged, r=0: vacuous)."""
    b, d, u = op
    return r * b, r * d, 1.0 - r * (b + d)


def fuse(opinions, present):
    """opinions: list of (b,d,u) each (B,K); present: (B,M) bool mask."""
    B, K = opinions[0][0].shape
    ones = torch.ones(B, K, device=opinions[0][0].device)
    zeros = torch.zeros_like(ones)
    acc = (zeros, zeros, ones)  # vacuous
    for m, (b, d, u) in enumerate(opinions):
        p = present[:, m:m + 1].float()
        op = (b * p, d * p, u * p + (1 - p))  # absent -> vacuous
        acc = ds_combine(acc, op)
    return acc


# ---------------------------------------------------------------- losses
def _kl_beta(a1, b1, a2, b2):
    """KL(Beta(a1,b1) || Beta(a2,b2))."""
    return (torch.lgamma(a2) + torch.lgamma(b2) - torch.lgamma(a2 + b2)
            - torch.lgamma(a1) - torch.lgamma(b1) + torch.lgamma(a1 + b1)
            + (a1 - a2) * torch.digamma(a1) + (b1 - b2) * torch.digamma(b1)
            + (a2 - a1 + b2 - b1) * torch.digamma(a1 + b1))


def _prior(base, like):
    """Prior Beta(W*a, W*(1-a)) with W=2 (subjective-logic base rate a; a=0.5 -> uniform Beta(1,1))."""
    base = torch.as_tensor(base, dtype=like.dtype, device=like.device)
    return 2.0 * base, 2.0 * (1.0 - base)


def evidential_surv_loss(e_pos, e_neg, bin_idx, event, kl_weight=0.0, base=0.5):
    """
    Expected discrete-time survival NLL under the Beta posterior over each hazard.
    bin_idx: (B,) interval of event/censoring; event: (B,) 1=event, 0=censored.
    base: per-interval base rate (baseline hazard, shape (K,) or scalar). With no evidence the
          hazard defaults to the base rate instead of 0.5, so "uncertain" does not mean "high risk".
    Convention: a censored patient is known to have survived its censoring interval.
    """
    a0, b0 = _prior(base, e_pos)
    a, b = e_pos + a0, e_neg + b0
    S = a + b
    E_log_h = torch.digamma(a) - torch.digamma(S)
    E_log_1mh = torch.digamma(b) - torch.digamma(S)
    K = a.shape[1]
    ar = torch.arange(K, device=a.device)[None]
    before = (ar < bin_idx[:, None]).float()
    at = (ar == bin_idx[:, None]).float()
    ev = event[:, None].float()
    nll = -(before * E_log_1mh + at * (ev * E_log_h + (1 - ev) * E_log_1mh)).sum(1)
    loss = nll.mean()
    if kl_weight > 0:
        observed = before + at
        y = at * ev  # 1 where event observed
        a0b, b0b = a0.expand_as(a), b0.expand_as(b)
        # remove the evidence for the observed outcome, penalise what remains (misleading evidence)
        a_t = y * a0b + (1 - y) * a
        b_t = (1 - y) * b0b + y * b
        kl = (_kl_beta(a_t, b_t, a0b, b0b) * observed).sum(1).mean()
        loss = loss + kl_weight * kl
    return loss


# ---------------------------------------------------------------- readouts
def survival_curve(e_pos, e_neg, base=0.5):
    """Expected S(t_k) = prod_{j<=k} (1 - E[h_j]), E[h] = b + base*u (projected probability) -> (B,K)."""
    a0, b0 = _prior(base, e_pos)
    h = (e_pos + a0) / (e_pos + e_neg + a0 + b0)
    return torch.cumprod(1.0 - h, dim=1)


def risk_score(e_pos, e_neg, base=0.5):
    """Higher = worse. Negative restricted mean survival in bin units."""
    return -survival_curve(e_pos, e_neg, base).sum(1)


def patient_uncertainty(u, e_pos, e_neg, base=0.5):
    """Interval uncertainties weighted by probability of still being at risk."""
    S = survival_curve(e_pos, e_neg, base)
    at_risk = torch.cat([torch.ones_like(S[:, :1]), S[:, :-1]], 1)
    return (u * at_risk).sum(1) / at_risk.sum(1)


def sample_survival(e_pos, e_neg, n=200, base=0.5):
    """Monte-Carlo survival curves from the Beta posteriors -> (n,B,K) for credible bands."""
    a0, b0 = _prior(base, e_pos)
    dist = torch.distributions.Beta(e_pos + a0, e_neg + b0)
    h = dist.sample((n,))
    return torch.cumprod(1.0 - h, dim=2)


# ---------------------------------------------------------------- binary radiogenomic heads
class EvidentialBinaryHead(nn.Module):
    """Same Beta machinery for EGFR / KRAS mutation status (one Beta per target)."""
    def __init__(self, in_dim, n_targets):
        super().__init__()
        self.fc = nn.Linear(in_dim, 2 * n_targets)
        self.t = n_targets

    def forward(self, z):
        e = F.softplus(self.fc(z)).view(-1, self.t, 2)
        return e[..., 0], e[..., 1]


def evidential_binary_loss(e_pos, e_neg, y, mask, kl_weight=0.0, base=0.5):
    """y,mask: (B,T); mask=0 where label unknown. base: per-target prevalence (base rate)."""
    a0, b0 = _prior(base, e_pos)
    a, b = e_pos + a0, e_neg + b0
    S = a + b
    ll = y * (torch.digamma(a) - torch.digamma(S)) + (1 - y) * (torch.digamma(b) - torch.digamma(S))
    loss = -(ll * mask).sum() / mask.sum().clamp_min(1)
    if kl_weight > 0:
        a0b, b0b = a0.expand_as(a), b0.expand_as(b)
        a_t = y * a0b + (1 - y) * a
        b_t = (1 - y) * b0b + y * b
        loss = loss + kl_weight * (_kl_beta(a_t, b_t, a0b, b0b) * mask).sum() / mask.sum().clamp_min(1)
    return loss
