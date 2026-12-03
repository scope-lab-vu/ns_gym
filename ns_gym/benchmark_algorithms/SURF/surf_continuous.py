"""SURF for continuous-control ns_gym environments (e.g. MuJoCo Ant, Pendulum).

The world model is a frozen Bayesian MLP body plus a small Bayesian adapter:

    mu(s, u) = mu_body(s, 0) + h(s, u),     h(x) = W [s, u] + b

The body is evaluated at u = 0; the adapter is warm-started to the body's own
action gain (h = w0 u), so before any change the composed model reproduces the
body. After every real transition:

1. Surprise: per state dimension, delta_d = (ds_d - mean_d)^2 / S_d with S the
             posterior + aleatoric predictive variance.
2. Smooth:   one drift filter per dimension, delta_bar_d (baseline: Eq. 7).
3. Forget:   every ``k_forget`` steps, kappa_d <- max(kappa_min, kappa_d / max(delta_bar_d, 1))
             and the adapter's precision is reset to tau0 + kappa (tau_pre - tau0) (Eq. 11).
4. Refit:    ELBO steps on the adapter over a minibatch of the post-change
             buffer, with KL to the fixed reference N(mu_pre, sigma0^2) (Eq. 13).

Actions come from CVaR-CEM over K posterior samples of the composed model.

Example::

    agent = SURFContinuous(ns_env, termination_fn=ant_termination)
    agent.pretrain(ns_env, n_steps=50000)   # stationary (frozen) dynamics
    obs, _ = ns_env.reset(seed=0); agent.reset()
    while not (done or trunc):
        obs, r, done, trunc, info = ns_env.step(agent.act(obs))
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ns_gym.base as base

from .common import (BayesianLinear, PerDimDriftFilter, cvar_rows, default_device,
                     fixed_posterior_draws, parse_obs, to_numpy)

SURPRISE_DRAWS = 8       # posterior draws in the per-dim surprise
ADAPTER_PRIOR_STD = 0.1  # sigma0 of the adapter's reference prior
ADAPTER_INIT_STD = 1e-3  # initial adapter posterior std
KAPPA_MIN = 1e-3
ELBO_MC = 3
ELBO_BATCH = 256
ELITE_FRAC = 0.1
N_BASELINE = 20000       # pre-change transitions used for the Eq. (7) baseline


class GaussianBNN(nn.Module):
    """Bayesian MLP: (s, u) -> mean and log-variance of [s' - s, r].

    Inputs are normalized and outputs standardized internally; ``forward``
    returns raw units.
    """

    def __init__(self, obs_dim, act_dim, hid_size=256, num_layers=3, beta=1.0, device="cpu"):
        super().__init__()
        self.obs_dim, self.act_dim, self.beta, self.device = obs_dim, act_dim, beta, device
        out = obs_dim + 1
        sizes = [obs_dim + act_dim] + [hid_size] * (num_layers - 1) + [2 * out]
        self.layers = nn.ModuleList(BayesianLinear(sizes[i], sizes[i + 1])
                                    for i in range(len(sizes) - 1))
        self.max_logvar = nn.Parameter(0.5 * torch.ones(out))
        self.min_logvar = nn.Parameter(-10.0 * torch.ones(out))
        for name, n in (("in_mu", obs_dim + act_dim), ("in_std", obs_dim + act_dim),
                        ("out_mu", out), ("out_std", out)):
            self.register_buffer(name, torch.zeros(n) if "mu" in name else torch.ones(n))
        self.to(device)

    def forward(self, obs, act, sample=True, groups=1):
        h = (torch.cat([obs, act], -1) - self.in_mu) / self.in_std
        for layer in self.layers[:-1]:
            h = F.silu(layer(h, sample=sample, num_weight_groups=groups))
        mean, lv = self.layers[-1](h, sample=sample, num_weight_groups=groups).chunk(2, -1)
        lv = self.max_logvar - F.softplus(self.max_logvar - lv)
        lv = self.min_logvar + F.softplus(lv - self.min_logvar)
        return mean * self.out_std + self.out_mu, lv + 2.0 * torch.log(self.out_std)

    def elbo_loss(self, obs, act, tgt, n_data, n_mc=3):
        nll = 0.0
        for _ in range(n_mc):
            mean, lv = self.forward(obs, act)
            z = (tgt - mean) / self.out_std                    # standardized residual
            lv_s = lv - 2.0 * torch.log(self.out_std)
            nll = nll + (0.5 * (lv_s + z ** 2 / torch.exp(lv_s))).mean()
        kl = sum(l.kl_divergence() for l in self.layers)
        return nll / n_mc + self.beta * kl / n_data


class Adapter(nn.Module):
    """One Bayesian linear layer h(s, u) = W [s, u] + b, warm-started to w0 u."""

    def __init__(self, obs_dim, act_dim, w0):
        super().__init__()
        self.lin = BayesianLinear(obs_dim + act_dim, obs_dim, prior_std=ADAPTER_PRIOR_STD)
        rho0 = math.log(math.expm1(ADAPTER_INIT_STD))
        with torch.no_grad():
            self.lin.weight_mu.zero_()
            self.lin.weight_mu[:, obs_dim:] = torch.as_tensor(w0, dtype=torch.float32)
            self.lin.bias_mu.zero_()
            self.lin.weight_rho.fill_(rho0)
            self.lin.bias_rho.fill_(rho0)
        self.lin.anchor_prior_to_current(include_sigma=True)

    def forward(self, obs, act, sample=True, groups=1):
        return self.lin(torch.cat([obs, act], -1), sample=sample, num_weight_groups=groups)


class PreChangeRetention:
    """Forgetting of Sec. 4.1.3: snapshot the adapter's precision tau_pre at the
    change; each step sets the posterior std to (tau0 + kappa (tau_pre - tau0))^-1/2
    per output row. The ELBO reference is fixed at N(mu_pre, sigma0^2)."""

    def __init__(self, layer):
        self.layer = layer
        self.kappa = np.ones(layer.out_features)
        self.tau0 = 1.0 / layer.prior_std ** 2
        with torch.no_grad():
            self.tau_pre = (layer.weight_sigma.pow(-2), layer.bias_sigma.pow(-2))
            layer.prior_weight_mu.copy_(layer.weight_mu)
            layer.prior_bias_mu.copy_(layer.bias_mu)
            layer.prior_weight_sigma.fill_(layer.prior_std)
            layer.prior_bias_sigma.fill_(layer.prior_std)

    @torch.no_grad()
    def step(self, delta_bar):
        rho = 1.0 / np.maximum(np.asarray(delta_bar, dtype=np.float64), 1.0)
        self.kappa = np.maximum(self.kappa * rho, KAPPA_MIN)
        k = torch.as_tensor(self.kappa, dtype=torch.float32, device=self.layer.weight_mu.device)
        for tau_pre, rho_p, kk in ((self.tau_pre[0], self.layer.weight_rho, k.view(-1, 1)),
                                   (self.tau_pre[1], self.layer.bias_rho, k)):
            sig = (self.tau0 + kk * (tau_pre - self.tau0)).rsqrt()
            rho_p.copy_(torch.log(torch.expm1(sig).clamp_min(1e-12)))
        return bool((rho < 1.0).any())


class SURFContinuous(base.Agent):
    """SURF agent for continuous-action ns_gym environments.

    Args:
        env: the ns_gym env (used for its observation and action spaces).
        device: torch device (default: cuda if available).
        reward_fn: optional ``reward_fn(obs, act, next_obs) -> (B,)`` tensor used
            in the planner. Default: the model's learned reward channel.
        termination_fn: optional ``termination_fn(next_obs) -> (B,)`` bool tensor;
            imagined trajectories stop collecting reward once terminated.
        horizon, n_cem_iters, n_candidates, k_models: CVaR-CEM budget (H, I, J,
            K posterior samples).
        cvar_alpha: CVaR tail fraction over the K samples (1 = mean).
        gamma: planning discount.
        k_forget: forgetting period in steps.
        adapter_lr, adapter_steps: Adam step size and ELBO steps per real step.
        hid_size, num_layers: body width and depth.
        change_step: step from which the dynamics are treated as changed
            (0 = from the start). None waits for an ns_gym change notification.
        seed: planner RNG seed.
    """

    def __init__(self, env, device=None, reward_fn=None, termination_fn=None, horizon=30,
                 n_cem_iters=5, n_candidates=500, k_models=10, cvar_alpha=1.0, gamma=0.99,
                 k_forget=5, adapter_lr=3e-3, adapter_steps=5, hid_size=256, num_layers=3,
                 change_step=0, seed=0):
        super().__init__()
        space = env.observation_space
        space = space.spaces["state"] if hasattr(space, "spaces") and "state" in space.spaces else space
        self.obs_dim = int(np.prod(space.shape))
        self.act_low = np.asarray(env.action_space.low, dtype=np.float32).ravel()
        self.act_high = np.asarray(env.action_space.high, dtype=np.float32).ravel()
        self.act_shape = env.action_space.shape
        self.act_dim = self.act_low.size
        self.device = default_device(device)
        self.reward_fn, self.termination_fn = reward_fn, termination_fn
        self.horizon, self.n_cem_iters, self.n_candidates = horizon, n_cem_iters, n_candidates
        self.k_models, self.cvar_alpha, self.gamma = k_models, cvar_alpha, gamma
        self.k_forget, self.adapter_lr, self.adapter_steps = k_forget, adapter_lr, adapter_steps
        self.change_step = change_step
        self.rng = np.random.default_rng(seed)
        self.body = GaussianBNN(self.obs_dim, self.act_dim, hid_size, num_layers, device=self.device)
        self._init_state, self.w0, self.baseline = None, None, None
        rng_a = self.act_high - self.act_low
        self._sigma0, self._sigma_min = rng_a / 4.0, rng_a / 80.0

    # ── pretraining / persistence ─────────────────────────────────────────────
    def pretrain(self, env, n_steps=20000, epochs=100, batch=256, lr=1e-3, seed=0):
        """Collect ``n_steps`` transitions with uniform random actions on the
        stationary dynamics (an ns_gym env is frozen meanwhile) and fit the body
        by its ELBO. Returns the final mean one-step error on the data."""
        frozen = getattr(env, "frozen", None)
        if frozen is not None:
            env.freeze(True)
        rng = np.random.default_rng(seed)
        O, A, N, R = [], [], [], []
        obs = self._state(env.reset(seed=seed)[0])
        for _ in range(n_steps):
            a = rng.uniform(self.act_low, self.act_high).astype(np.float32)
            nxt, r, term, trunc, _ = env.step(a.reshape(self.act_shape))
            nxt = self._state(nxt)
            O.append(obs); A.append(a); N.append(nxt)
            R.append(float(getattr(r, "reward", r)))
            obs = self._state(env.reset()[0]) if (term or trunc) else nxt
        if frozen is not None:
            env.freeze(frozen)
        T = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        O, A, N, R = T(O), T(A), T(N), T(R).unsqueeze(1)
        tgt = torch.cat([N - O, R], 1)
        b = self.body
        with torch.no_grad():
            x = torch.cat([O, A], 1)
            b.in_mu.copy_(x.mean(0)); b.in_std.copy_(x.std(0).clamp_min(1e-6))
            b.out_mu.copy_(tgt.mean(0)); b.out_std.copy_(tgt.std(0).clamp_min(1e-6))
        torch.manual_seed(seed)
        opt = torch.optim.Adam(b.parameters(), lr=lr)
        for _ in range(epochs):
            for idx in torch.randperm(n_steps, device=self.device).split(batch):
                opt.zero_grad()
                b.elbo_loss(O[idx], A[idx], tgt[idx], n_steps).backward()
                opt.step()
        with torch.no_grad():
            err = (b(O, A, sample=False)[0][:, :self.obs_dim] - (N - O)).norm(dim=1).mean()
        self._setup(O[:N_BASELINE], A[:N_BASELINE], N[:N_BASELINE])
        return float(err)

    def save_model(self, path):
        torch.save(dict(state=self._init_state, w0=self.w0, baseline=self.baseline), path)

    def load_model(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.body.load_state_dict(ck["state"])
        self._init_state = copy.deepcopy(self.body.state_dict())
        self.w0, self.baseline = ck["w0"], ck["baseline"]
        self.reset()

    @torch.no_grad()
    def _setup(self, O, A, N):
        """Store the pretrained body, measure its action gain w0 (central
        difference at u = +-half the action range per dimension) and the
        Eq. (7) per-dim surprise baseline of the t = 0 composed model."""
        self._init_state = copy.deepcopy(self.body.state_dict())
        probe = O[:3000]
        w0 = np.zeros((self.obs_dim, self.act_dim))
        for i in range(self.act_dim):
            u = torch.zeros(probe.shape[0], self.act_dim, device=self.device)
            du = float(self.act_high[i] - self.act_low[i]) / 4.0
            u[:, i] = du
            plus = self.body(probe, u, sample=False)[0][:, :self.obs_dim]
            u[:, i] = -du
            minus = self.body(probe, u, sample=False)[0][:, :self.obs_dim]
            w0[:, i] = ((plus - minus) / (2 * du)).mean(0).cpu().numpy()
        self.w0 = w0
        self.adapter = Adapter(self.obs_dim, self.act_dim, w0).to(self.device)
        self.baseline = np.concatenate([self._surprise(O[i:i + 4096], A[i:i + 4096], N[i:i + 4096])
                                        for i in range(0, O.shape[0], 4096)]).mean(0)
        self.reset()

    # ── composed model ────────────────────────────────────────────────────────
    def _predict(self, obs, act, sample=True, groups=1):
        """Composed prediction: (delta mean, logvar) of the state, body at u = 0."""
        mean, lv = self.body(obs, torch.zeros_like(act), sample=sample, groups=groups)
        return mean[:, :self.obs_dim] + self.adapter(obs, act, sample=sample, groups=groups), \
            lv[:, :self.obs_dim]

    @torch.no_grad()
    def _surprise(self, O, A, N):
        """Per-dim surprise (B, obs_dim): (ds - mean)^2 / (Var_draws + sigma_aleatoric^2)."""
        ms = torch.stack([self._predict(O, A)[0] for _ in range(SURPRISE_DRAWS)])
        lv = self._predict(O, A, sample=False)[1]
        S = ms.var(0, unbiased=False) + torch.exp(lv) + 1e-12
        return ((N - O - ms.mean(0)) ** 2 / S).cpu().numpy()

    # ── episode control ───────────────────────────────────────────────────────
    def reset(self):
        """Start an episode from the pretrained model."""
        self.body.load_state_dict(self._init_state)
        self.adapter = Adapter(self.obs_dim, self.act_dim, self.w0).to(self.device)
        self.opt = torch.optim.Adam(self.adapter.parameters(), lr=self.adapter_lr)
        self.drift = PerDimDriftFilter(self.obs_dim, self.baseline)
        self.retention = None
        self.buffer, self.t, self.post, self.changed = [], 0, 0, False
        self.n_forgets, self._pending = 0, None
        self._mu = np.zeros((self.horizon, self.act_dim), dtype=np.float32)

    def notify_change(self):
        """Snapshot the adapter's pre-change belief and start drift detection.
        Only the first call in an episode has an effect."""
        if not self.changed:
            self.changed = True
            self.drift.reset()
            self.retention = PreChangeRetention(self.adapter.lin)
            self._mu[:] = 0.0

    # ── SURF loop ─────────────────────────────────────────────────────────────
    def update(self, obs, action, reward=None, next_obs=None, done=False):
        """Fold one real transition into the model. ``act`` calls this itself
        for the previous step, so calling it explicitly is optional."""
        self._pending = None
        T = lambda x: torch.as_tensor(np.asarray(x, np.float32).reshape(1, -1), device=self.device)
        o, a, n = T(self._state(obs)), T(action), T(self._state(next_obs))
        self.drift.update(self._surprise(o, a, n)[0])
        self.t += 1
        if not self.changed:
            return
        self.buffer.append(torch.cat([o, a, n], 1))
        self.post += 1
        if self.post % self.k_forget == 0 and self.retention.step(self.drift.delta_bar):
            self.n_forgets += 1
        # ELBO on the adapter: residual r = ds - mu_body(s, 0), noise = body's aleatoric.
        D = torch.cat(self.buffer)
        idx = (torch.randint(0, len(D), (ELBO_BATCH,), device=self.device)
               if len(D) > ELBO_BATCH else torch.arange(len(D), device=self.device))
        o, a, n = D[idx].split([self.obs_dim, self.act_dim, self.obs_dim], 1)
        with torch.no_grad():
            m0, lv0 = self.body(o, torch.zeros_like(a), sample=False)
            r = n - o - m0[:, :self.obs_dim]
            s2 = torch.exp(lv0[:, :self.obs_dim]).clamp_min(1e-8)
        for _ in range(self.adapter_steps):
            self.opt.zero_grad()
            nll = sum((0.5 * (torch.log(s2) + (r - self.adapter(o, a)) ** 2 / s2)).mean()
                      for _ in range(ELBO_MC)) / ELBO_MC
            (nll + self.adapter.lin.kl_divergence() / len(D)).backward()
            torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), 10.0)
            self.opt.step()

    def act(self, obs, *args, **kwargs):
        """Fold in the previous transition (if not done via ``update``), then plan."""
        assert self._init_state is not None, "call pretrain() or load_model() first"
        state, notified, rel_t = parse_obs(obs)
        s = self._state(state)
        if rel_t is not None and int(rel_t) == 0 and self.t > 0:
            self.reset()                            # new episode
        if notified:
            self.notify_change()
        if self._pending is not None:
            self.update(*self._pending, None, s)
        if self.change_step is not None and self.t >= self.change_step:
            self.notify_change()
        a = self._plan(s)
        self._pending = (s, a)
        return a.reshape(self.act_shape)

    def _state(self, obs):
        return to_numpy(parse_obs(obs)[0]).astype(np.float32).ravel()

    # ── CVaR-CEM planner ──────────────────────────────────────────────────────
    @torch.no_grad()
    def _returns(self, s0, cand, store):
        """Discounted imagined returns (J, K); scenario k keeps posterior draw k
        of body and adapter for the whole rollout."""
        J, H, _ = cand.shape
        K = self.k_models
        acts = torch.as_tensor(np.repeat(cand, K, 0), device=self.device)       # row j*K + k
        obs = torch.as_tensor(s0, device=self.device).expand(J * K, -1)
        ret = torch.zeros(J * K, device=self.device)
        alive = torch.ones(J * K, dtype=torch.bool, device=self.device)
        disc = 1.0
        with fixed_posterior_draws(K, store=store):
            for t in range(H):
                u = acts[:, t]
                delta, _ = self._predict(obs, u, sample=K > 1)
                nxt = obs + delta
                if self.reward_fn is not None:
                    rew = self.reward_fn(obs, u, nxt)
                else:                               # learned reward at the real action
                    rew = self.body(obs, u, sample=K > 1)[0][:, -1]
                ret += disc * rew * alive
                if self.termination_fn is not None:
                    alive &= ~self.termination_fn(nxt)
                obs, disc = nxt, disc * self.gamma
        return ret.view(J, K).cpu().numpy()

    def _plan(self, s0):
        H, A, J = self.horizon, self.act_dim, self.n_candidates
        mu = np.concatenate([self._mu[1:], np.zeros((1, A), np.float32)])      # warm start
        sigma = np.tile(self._sigma0, (H, 1))
        n_elite = max(1, int(ELITE_FRAC * J))
        store = {}                                  # one posterior draw set per decision
        for _ in range(self.n_cem_iters):
            cand = np.clip(mu + sigma * self.rng.normal(size=(J, H, A)),
                           self.act_low, self.act_high).astype(np.float32)
            scores = cvar_rows(self._returns(s0, cand, store), self.cvar_alpha)
            elite = cand[np.argpartition(-scores, n_elite - 1)[:n_elite]]
            mu, sigma = elite.mean(0), np.maximum(elite.std(0), self._sigma_min)
        self._mu = mu.astype(np.float32)
        return self._mu[0].copy()


# ── reward / termination for gymnasium Ant-v5 (positions excluded from obs) ───
def ant_reward(obs, act, next_obs):
    """healthy (1) + forward velocity (qvel[0], obs index 13) - 0.5 |a|^2."""
    return 1.0 + next_obs[:, 13] - 0.5 * (act ** 2).sum(-1)


def ant_termination(next_obs):
    """Unhealthy when the torso height z (obs index 0) leaves [0.2, 1.0]."""
    z = next_obs[:, 0]
    return (z < 0.2) | (z > 1.0) | ~torch.isfinite(next_obs).all(-1)
