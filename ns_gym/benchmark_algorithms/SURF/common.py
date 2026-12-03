"""Building blocks shared by discrete and continuous SURF: a mean-field Bayesian
linear layer, the drift filters, and small helpers."""
import contextlib
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

# Active fixed-draw scope: {"M": K, "noise": {layer: (eps_w, eps_b)}} or None.
_FIXED_DRAWS = None


@contextlib.contextmanager
def fixed_posterior_draws(num_draws, store=None):
    """One posterior model sample per simulated trajectory (SURF Sec. 4.2).

    Inside the scope every sampled ``BayesianLinear`` draws K = ``num_draws``
    weight sets once and reuses them; row r of a batch uses set r % K. ``store``
    keeps the draws across scopes (one dict per real decision).
    """
    global _FIXED_DRAWS
    saved = _FIXED_DRAWS
    _FIXED_DRAWS = {"M": int(num_draws), "noise": {} if store is None else store}
    try:
        yield
    finally:
        _FIXED_DRAWS = saved


class BayesianLinear(nn.Module):
    """Linear layer with posterior q(w) = N(mu, softplus(rho)^2) and a per-weight
    Gaussian KL prior N(prior_mu, prior_sigma^2)."""

    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.prior_std = prior_std
        self.weight_mu = Parameter(torch.empty(out_features, in_features))
        self.weight_rho = Parameter(torch.full((out_features, in_features), -3.0))
        self.bias_mu = Parameter(torch.zeros(out_features))
        self.bias_rho = Parameter(torch.full((out_features,), -3.0))
        nn.init.kaiming_uniform_(self.weight_mu, nonlinearity="relu")
        self.register_buffer("prior_weight_mu", torch.zeros(out_features, in_features))
        self.register_buffer("prior_bias_mu", torch.zeros(out_features))
        self.register_buffer("prior_weight_sigma",
                             torch.full((out_features, in_features), float(prior_std)))
        self.register_buffer("prior_bias_sigma", torch.full((out_features,), float(prior_std)))

    @property
    def weight_sigma(self):
        return F.softplus(self.weight_rho)

    @property
    def bias_sigma(self):
        return F.softplus(self.bias_rho)

    def forward(self, x, sample=True, num_weight_groups=1):
        """sample=False uses the means. Otherwise M weight sets are drawn (M =
        the fixed-draw scope's K, else ``num_weight_groups``); row r uses set r % M."""
        if not sample:
            return F.linear(x, self.weight_mu, self.bias_mu)
        fixed = _FIXED_DRAWS
        if fixed is None and num_weight_groups <= 1:
            return F.linear(x, self.weight_mu + self.weight_sigma * torch.randn_like(self.weight_mu),
                            self.bias_mu + self.bias_sigma * torch.randn_like(self.bias_mu))
        M = fixed["M"] if fixed is not None else num_weight_groups
        B, in_f = x.shape
        assert B % M == 0, f"batch {B} not divisible by {M} weight groups"
        if fixed is not None and self in fixed["noise"]:
            noise_w, noise_b = fixed["noise"][self]
        else:
            noise_w = torch.randn(M, self.out_features, in_f, device=x.device, dtype=x.dtype)
            noise_b = torch.randn(M, self.out_features, device=x.device, dtype=x.dtype)
            if fixed is not None:
                fixed["noise"][self] = (noise_w, noise_b)
        weight = self.weight_mu.unsqueeze(0) + self.weight_sigma.unsqueeze(0) * noise_w
        bias = self.bias_mu.unsqueeze(0) + self.bias_sigma.unsqueeze(0) * noise_b
        y = torch.bmm(x.view(B // M, M, in_f).permute(1, 0, 2), weight.transpose(1, 2))
        return (y + bias.unsqueeze(1)).permute(1, 0, 2).reshape(B, self.out_features)

    def kl_divergence(self):
        def _kl(mu, sig, pmu, psig):
            return 0.5 * ((sig / psig) ** 2 + ((mu - pmu) / psig) ** 2 - 1.0
                          + 2.0 * (torch.log(psig) - torch.log(sig))).sum()
        return (_kl(self.weight_mu, self.weight_sigma, self.prior_weight_mu, self.prior_weight_sigma)
                + _kl(self.bias_mu, self.bias_sigma, self.prior_bias_mu, self.prior_bias_sigma))

    @torch.no_grad()
    def anchor_prior_to_current(self, include_sigma=False):
        self.prior_weight_mu.copy_(self.weight_mu)
        self.prior_bias_mu.copy_(self.bias_mu)
        if include_sigma:
            self.prior_weight_sigma.copy_(self.weight_sigma)
            self.prior_bias_sigma.copy_(self.bias_sigma)


class DriftFilter:
    """Signed, equal-weight drift filter (the "smooth" step).

    Before ``reset()`` (the change notification) updates calibrate the baseline
    b; afterwards ``delta_bar = 1 + mean(delta_n - b)`` over all post-change
    samples. ``set_baseline`` presets b (paper Eq. 7).
    """

    def __init__(self, baseline=None):
        self._b_sum, self._b_n = (0.0, 0) if baseline is None else (float(baseline), 1)
        self._calibrating = True
        self._sum, self._n = 0.0, 0

    @property
    def baseline(self):
        return self._b_sum / self._b_n if self._b_n else 1.0

    def reset(self):
        self._calibrating = False
        self._sum, self._n = 0.0, 0

    def update(self, delta_n):
        if self._calibrating:
            self._b_sum += float(delta_n)
            self._b_n += 1
        else:
            self._sum += float(delta_n) - self.baseline
            self._n += 1

    @property
    def delta_bar(self):
        return 1.0 + (self._sum / self._n if self._n else 0.0)


class PerDimDriftFilter:
    """One ``DriftFilter`` per output dimension."""

    def __init__(self, n_dims, baseline=None):
        b = [None] * n_dims if baseline is None else np.broadcast_to(baseline, (n_dims,))
        self.filters = [DriftFilter(None if v is None else float(v)) for v in b]

    def reset(self):
        for f in self.filters:
            f.reset()

    def update(self, vec):
        for f, v in zip(self.filters, np.asarray(vec, dtype=np.float64).ravel()):
            f.update(v)

    @property
    def delta_bar(self):
        return np.array([f.delta_bar for f in self.filters])


def cvar_rows(Z, alpha):
    """Empirical CVaR_alpha of each row: mean of its ceil(alpha*m) lowest values."""
    k = max(1, int(np.ceil(alpha * Z.shape[1])))
    return Z.mean(axis=1) if k >= Z.shape[1] else np.sort(Z, axis=1)[:, :k].mean(axis=1)


def parse_obs(obs):
    """ns_gym observation -> (state, change_notified, relative_time)."""
    if isinstance(obs, dict) and "state" in obs:
        changed = any(int(v) for v in (obs.get("env_change") or {}).values())
        return obs["state"], changed, obs.get("relative_time")
    return obs, False, None


def to_numpy(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def default_device(device=None):
    return str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
