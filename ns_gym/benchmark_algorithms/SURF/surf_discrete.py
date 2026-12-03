"""SURF for discrete grid worlds (ns_gym FrozenLake and Bridge).

SURF adapts a pretrained Bayesian world model online and plans on it with
CVaR-CEM. After every real transition (s, a, s'):

1. Surprise: delta_n = -log p(s') / H(p), clipped at ``clip_delta_n``.
2. Smooth:   a drift filter gives delta_bar = 1 + mean(delta_n - b), with b the
             pre-change baseline (Eq. 7).
3. Forget:   rho = 1 / max(delta_bar, 1), kappa <- kappa * rho, and
             alpha = c + kappa (alpha_pre - c) + (alpha_head - alpha_pre) + N_post (Eq. 9).
4. Refit:    the Dirichlet head is retrained on all post-change transitions
             (Eq. 12), and the conjugate counts N_post are updated.

The world model is a Bayesian MLP with a Dirichlet head over the K = 3 slip
directions of an action, in ns_gym's order [a, (a+1) % 4, (a-1) % 4].

Example::

    agent = SURFDiscrete(ns_env)
    agent.pretrain()                     # fits the pre-change dynamics
    obs, _ = ns_env.reset(seed=0); agent.reset()
    while not done:
        obs, r, done, trunc, info = ns_env.step(agent.act(obs))
"""
import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ns_gym.base as base

from .common import (BayesianLinear, DriftFilter, cvar_rows, default_device,
                     fixed_posterior_draws, parse_obs, to_numpy)

ALPHA_FLOOR = 1e-3       # floor on every Dirichlet concentration
CONC_PRIOR = 0.1         # symmetric prior concentration c
EPS = 1e-6
SURPRISE_DRAWS = 20      # posterior draws averaged in the surprise's predictive
RHO_FLOOR = 1e-3         # lower clip on rho per forgetting step
ELITE_FRAC = 0.1
ACTION_SMOOTH = 0.05     # Laplace smoothing of the CEM's categorical refit
HOLE_REWARD = -1.0       # planner-internal reward for entering a hole
GRID_DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))   # LEFT, DOWN, RIGHT, UP
DIR_OFFSETS = (0, 1, -1)                            # ns_gym slip order


class Grid:
    """Map geometry of an ns_gym FrozenLake / Bridge env."""

    def __init__(self, desc):
        self.desc = tuple(desc)
        self.nrow, self.ncol = len(desc), len(desc[0])
        self.n_states, self.n_actions, self.k_dir = self.nrow * self.ncol, 4, len(DIR_OFFSETS)
        self.flat = [c for row in desc for c in row]
        self.terminal = np.array([c in "GH" for c in self.flat])
        # dir_cells[s, a, k]: the cell slip direction k of action a lands in from s.
        self.dir_cells = np.array([[[self.move(s, (a + o) % 4) for o in DIR_OFFSETS]
                                    for a in range(4)] for s in range(self.n_states)])

    @classmethod
    def from_env(cls, env):
        u = env.unwrapped
        raw = getattr(u, "desc", None)
        raw = getattr(u, "map", None) if raw is None else raw
        if raw is None:
            raise ValueError(f"SURFDiscrete supports FrozenLake and Bridge, not {type(u).__name__}")
        return cls(["".join(c.decode() if isinstance(c, (bytes, np.bytes_)) else str(c)
                            for c in row) for row in np.asarray(raw)])

    def move(self, s, a):
        r, c = divmod(int(s), self.ncol)
        r2, c2 = r + GRID_DELTAS[a][0], c + GRID_DELTAS[a][1]
        return r2 * self.ncol + c2 if 0 <= r2 < self.nrow and 0 <= c2 < self.ncol else int(s)

    def direction_of(self, s, a, s2):
        hits = np.flatnonzero(self.dir_cells[int(s), int(a)] == int(s2))
        return int(hits[0]) if hits.size else -1

    def goal_distance(self):
        """BFS distance to the nearest goal over non-hole cells."""
        dist = {i: 0 for i, c in enumerate(self.flat) if c == "G"}
        q = deque(dist)
        while q:
            c = q.popleft()
            for a in range(4):
                nb = self.move(c, a)
                if nb not in dist and self.flat[nb] != "H":
                    dist[nb] = dist[c] + 1
                    q.append(nb)
        far = max(dist.values(), default=0) + 1
        return np.array([dist.get(i, far) for i in range(self.n_states)], dtype=np.float64)


class DirichletBNN(nn.Module):
    """Bayesian MLP on one-hot (s, a) with a Dirichlet head over slip directions."""

    def __init__(self, grid, hid_size=256, num_layers=3, beta=0.1, device="cpu"):
        super().__init__()
        self.grid, self.device, self.beta = grid, device, beta
        sizes = [grid.n_states + grid.n_actions] + [hid_size] * (num_layers - 1)
        self.trunk = nn.ModuleList(BayesianLinear(sizes[i], sizes[i + 1])
                                   for i in range(len(sizes) - 1))
        self.head = BayesianLinear(hid_size, grid.k_dir)
        self.register_buffer("kappa", torch.tensor(1.0))           # retention of Eq. (9)
        self.register_buffer("conc_prior", torch.full((grid.k_dir,), CONC_PRIOR))
        self.register_buffer("counts", torch.zeros(grid.n_states, grid.n_actions, grid.k_dir))
        self.register_buffer("dir_cells", torch.as_tensor(grid.dir_cells))
        self.register_buffer("pre_w", torch.zeros(grid.k_dir, hid_size))
        self.register_buffer("pre_b", torch.zeros(grid.k_dir))
        self.pre_valid = False
        self.to(device)

    def make_input(self, s, a):
        s = torch.as_tensor(np.asarray(s, dtype=np.int64).reshape(-1), device=self.device)
        a = torch.as_tensor(np.asarray(a, dtype=np.int64).reshape(-1), device=self.device)
        return torch.cat([F.one_hot(s, self.grid.n_states),
                          F.one_hot(a, self.grid.n_actions)], dim=1).float()

    @torch.no_grad()
    def snapshot_pre_change(self):
        self.pre_w.copy_(self.head.weight_mu)
        self.pre_b.copy_(self.head.bias_mu)
        self.pre_valid = True

    def alpha(self, x, sample=True, groups=1):
        """Concentrations (B, K) and the cells (B, K) the K directions land in."""
        s = x[:, :self.grid.n_states].argmax(-1)
        a = x[:, self.grid.n_states:].argmax(-1)
        h = x
        for layer in self.trunk:
            h = F.silu(layer(h, sample=sample, num_weight_groups=groups))
        raw = self.head(h, sample=sample, num_weight_groups=groups)
        alpha_head = F.softplus(raw) + ALPHA_FLOOR
        cp = self.conc_prior
        if self.pre_valid:
            # Eq. (9): kappa discounts only the belief snapshotted at the change;
            # what the refit has moved the head by enters at full weight. The
            # pre-change output differs from the live one by a noise-free term.
            raw_pre = raw - F.linear(h, self.head.weight_mu - self.pre_w,
                                     self.head.bias_mu - self.pre_b)
            alpha_pre = F.softplus(raw_pre) + ALPHA_FLOOR
            alpha = cp + self.kappa * (alpha_pre - cp) + (alpha_head - alpha_pre)
        else:
            alpha = cp + self.kappa * (alpha_head - cp)
        return alpha.clamp_min(ALPHA_FLOOR) + self.counts[s, a], self.dir_cells[s, a]

    def p_cells(self, x, sample=True, groups=1, dirichlet_sample=False):
        """Next-cell distribution (B, n_states)."""
        alpha, cells = self.alpha(x, sample=sample, groups=groups)
        p_dir = (torch.distributions.Dirichlet(alpha).sample() if dirichlet_sample
                 else alpha / alpha.sum(-1, keepdim=True))
        return torch.zeros(x.shape[0], self.grid.n_states, device=x.device).scatter_add_(1, cells, p_dir)

    def elbo_loss(self, x, s2, n_data, n_mc=3):
        nll = sum(-torch.log(self.p_cells(x).clamp_min(EPS).gather(1, s2)).mean()
                  for _ in range(n_mc)) / n_mc
        kl = sum(l.kl_divergence() for l in [*self.trunk, self.head])
        return nll + self.beta * kl / n_data


class SURFDiscrete(base.Agent):
    """SURF agent for ns_gym FrozenLake and Bridge.

    Args:
        env: the ns_gym env. Used for its map and its pre-change slip
            distribution (``initial_prob_dist``).
        device: torch device (default: cuda if available).
        horizon, n_cem_iters, n_candidates, k_models, n_rollouts: CVaR-CEM budget
            (H, I, J, K posterior models, N rollouts per model).
        cvar_alpha: CVaR tail fraction (0 = worst rollout, 1 = mean).
        gamma: planning discount (the leaf value is gamma^dist(s, goal)).
        k_forget: forgetting / refit period in steps.
        retrain_lr, retrain_steps: Adam step size and steps per refit.
        clip_delta_n: clip on the per-step surprise (0 = off).
        change_step: step from which the dynamics are treated as changed
            (0 = from the start). None waits for an ns_gym change notification.
        seed: planner RNG seed.
    """

    def __init__(self, env, device=None, horizon=6, n_cem_iters=5, n_candidates=256,
                 k_models=10, n_rollouts=32, cvar_alpha=0.0, gamma=1.0, k_forget=1,
                 retrain_lr=1e-3, retrain_steps=5, clip_delta_n=2.0, change_step=0, seed=0):
        super().__init__()
        self.grid = Grid.from_env(env)
        self.pre_p = None
        e = env
        while e is not None and self.pre_p is None:        # find the ns_gym wrapper
            self.pre_p = getattr(e, "initial_prob_dist", None)
            e = getattr(e, "env", None)
        self.pre_p = np.asarray(self.pre_p if self.pre_p is not None else [1.0, 0.0, 0.0], float)
        self.device = default_device(device)
        self.horizon, self.n_cem_iters, self.n_candidates = horizon, n_cem_iters, n_candidates
        self.k_models, self.n_rollouts = k_models, n_rollouts
        self.cvar_alpha, self.gamma = cvar_alpha, gamma
        self.k_forget, self.retrain_lr, self.retrain_steps = k_forget, retrain_lr, retrain_steps
        self.clip_delta_n, self.change_step = clip_delta_n, change_step
        self.rng = np.random.default_rng(seed)

        g = self.grid
        self.bnn = DirichletBNN(g, device=self.device)
        self.reward_vec = np.array([1.0 if c == "G" else HOLE_REWARD if c == "H" else 0.0
                                    for c in g.flat])
        self.leaf_value = np.where(g.terminal, (self.reward_vec > 0).astype(float),
                                   gamma ** g.goal_distance())
        ss, aa = np.meshgrid(np.arange(g.n_states), np.arange(g.n_actions), indexing="ij")
        self._grid_x = self.bnn.make_input(ss.ravel(), aa.ravel())
        self._init_state = None
        self.baseline = None

    # ── pretraining / persistence ─────────────────────────────────────────────
    def pretrain(self, epochs=400, rows=20000, batch=512, lr=1e-3, goal_weight=1.35, seed=0):
        """Fit the model to the pre-change dynamics. (s, a) rows are drawn with
        weight goal_weight^(-distance to goal), so near-goal transitions are
        seen more often. Returns the mean total-variation error of the model."""
        g, rng = self.grid, np.random.default_rng(seed)
        torch.manual_seed(seed)
        usable = np.flatnonzero(~g.terminal)
        w = goal_weight ** (-g.goal_distance()[usable])
        S = rng.choice(usable, size=rows, p=w / w.sum())
        A = rng.integers(0, g.n_actions, size=rows)
        K = rng.choice(g.k_dir, size=rows, p=self.pre_p / self.pre_p.sum())
        X = self.bnn.make_input(S, A)
        S2 = torch.as_tensor(g.dir_cells[S, A, K], device=self.device).unsqueeze(1)
        opt = torch.optim.Adam(self.bnn.parameters(), lr=lr)
        for _ in range(epochs):
            for b in torch.randperm(rows, device=self.device).split(batch):
                opt.zero_grad()
                self.bnn.elbo_loss(X[b], S2[b], rows).backward()
                opt.step()
        self._setup()
        with torch.no_grad():
            p = self.bnn.p_cells(self._grid_x, sample=False).cpu().numpy()
        true = np.zeros_like(p)
        for i, (s, a) in enumerate(zip(*[v.ravel() for v in np.meshgrid(
                np.arange(g.n_states), np.arange(g.n_actions), indexing="ij")])):
            np.add.at(true[i], g.dir_cells[s, a], self.pre_p)
        keep = ~g.terminal[np.repeat(np.arange(g.n_states), g.n_actions)]
        return float(0.5 * np.abs(p - true).sum(1)[keep].mean())

    def save_model(self, path):
        torch.save(dict(state=self._init_state, desc=self.grid.desc), path)

    def load_model(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        assert tuple(ck["desc"]) == self.grid.desc, "checkpoint is for another map"
        self.bnn.load_state_dict(ck["state"])
        self._setup()

    def _setup(self):
        """Store the pretrained belief and its Eq. (7) surprise baseline: the
        expected clipped surprise over every valid (s, a) under pre_p."""
        self.bnn.kappa.fill_(1.0)
        self.bnn.counts.zero_()
        self.bnn.pre_valid = False
        self._init_state = copy.deepcopy(self.bnn.state_dict())
        g, vals = self.grid, []
        for s in np.flatnonzero(~g.terminal):
            for a in range(g.n_actions):
                vals.append(sum(p * self._surprise(s, a, g.dir_cells[s, a, k])
                                for k, p in enumerate(self.pre_p) if p > 0))
        self.baseline = float(np.mean(vals))
        self.reset()

    # ── episode control ───────────────────────────────────────────────────────
    def reset(self):
        """Start an episode from the pretrained belief."""
        self.bnn.load_state_dict(self._init_state)
        self.bnn.pre_valid = False
        self.opt = torch.optim.Adam([self.bnn.head.weight_mu, self.bnn.head.bias_mu],
                                    lr=self.retrain_lr)
        self.drift = DriftFilter(self.baseline)
        self.buffer, self.t, self.post, self.changed = [], 0, 0, False
        self.n_forgets, self._pending = 0, None

    def notify_change(self):
        """Snapshot the pre-change belief (Eq. 9) and start drift detection.
        Only the first call in an episode has an effect."""
        if not self.changed:
            self.changed = True
            self.drift.reset()
            self.bnn.snapshot_pre_change()

    # ── SURF loop ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _surprise(self, s, a, s2):
        """delta_n = -log p(s') / H(p), p averaged over posterior draws."""
        x = self.bnn.make_input([s] * SURPRISE_DRAWS, [a] * SURPRISE_DRAWS)
        p = self.bnn.p_cells(x, groups=SURPRISE_DRAWS).mean(0).clamp_min(EPS)
        d = float(-torch.log(p[int(s2)]) / (-(p * torch.log(p)).sum() + EPS))
        return min(d, self.clip_delta_n) if self.clip_delta_n > 0 else d

    def update(self, obs, action, reward=None, next_obs=None, done=False):
        """Fold one real transition into the model. ``act`` calls this itself
        for the previous step, so calling it explicitly is optional."""
        self._pending = None
        s, s2, a = self._index(obs), self._index(next_obs), int(action)
        d = self.grid.direction_of(s, a, s2)
        if d < 0:                                   # not a one-step move: skip
            return
        self.drift.update(self._surprise(s, a, s2))
        self.t += 1
        if not self.changed:                        # pre-change: calibrate only
            return
        self.bnn.counts[s, a, d] += 1.0
        self.buffer.append((s, a, s2))
        self.post += 1
        if self.post % self.k_forget == 0:
            db = self.drift.delta_bar
            if db > 1.0:                            # Eq. (8)
                rho = float(np.clip(1.0 / db, RHO_FLOOR, 1.0))
                self.bnn.kappa.mul_(rho)
                self.n_forgets += 1
            b = np.asarray(self.buffer)             # Eq. (12)
            x = self.bnn.make_input(b[:, 0], b[:, 1])
            y = torch.as_tensor(b[:, 2], device=self.device).unsqueeze(1)
            for _ in range(self.retrain_steps):
                self.opt.zero_grad()
                (-torch.log(self.bnn.p_cells(x, sample=False).clamp_min(EPS).gather(1, y))
                 .mean()).backward()
                self.opt.step()

    def act(self, obs, *args, **kwargs):
        """Fold in the previous transition (if not done via ``update``), then plan."""
        assert self._init_state is not None, "call pretrain() or load_model() first"
        state, notified, rel_t = parse_obs(obs)
        s = self._index(state)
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
        return a

    def _index(self, state):
        arr = to_numpy(parse_obs(state)[0])
        return int(arr.reshape(-1)[0]) if arr.size == 1 else int(np.argmax(arr))

    # ── CVaR-CEM planner ──────────────────────────────────────────────────────
    @torch.no_grad()
    def _transition_tensors(self, k):
        """k posterior transition tensors T[j, s, a, s'] (k = 0: the mean model).
        Model j keeps one weight draw for every (s, a); p is then Dirichlet-sampled."""
        g = self.grid
        if k == 0:
            p = self.bnn.p_cells(self._grid_x, sample=False).cpu().numpy()[None]
        else:
            with fixed_posterior_draws(k):
                p = self.bnn.p_cells(self._grid_x.repeat_interleave(k, 0), dirichlet_sample=True)
            p = p.cpu().numpy().reshape(-1, k, g.n_states).transpose(1, 0, 2)
        p = p.reshape(-1, g.n_states, g.n_actions, g.n_states) + EPS
        return p / p.sum(-1, keepdims=True)

    def _greedy_seed(self, s0):
        """CEM seed: the mean model's value-iteration policy unrolled from s0."""
        T = self._transition_tensors(0)[0]
        cont = ~self.grid.terminal
        V = np.zeros(self.grid.n_states)
        r = T @ self.reward_vec
        for _ in range(500):
            Q = r + self.gamma * T @ (V * cont)
            V_new = np.where(cont, Q.max(1), 0.0)
            if np.abs(V_new - V).max() < 1e-10:
                break
            V = V_new
        pi = np.full((self.horizon, self.grid.n_actions), ACTION_SMOOTH)
        s = s0
        for t in range(self.horizon):
            a = int(Q[s].argmax())
            pi[t, a] += 1.0
            s = int(T[s, a].argmax())
        return pi / pi.sum(1, keepdims=True)

    def _plan(self, s0):
        if self.grid.terminal[s0]:
            return 0
        J, H, A = self.n_candidates, self.horizon, self.grid.n_actions
        K, N = self.k_models, self.n_rollouts
        cdf = np.cumsum(self._transition_tensors(K), axis=-1)
        pi = self._greedy_seed(s0)
        n_elite = max(1, int(round(ELITE_FRAC * J)))
        model = np.tile(np.repeat(np.arange(K), N), J)
        for _ in range(self.n_cem_iters):
            seqs = (self.rng.random((J, H, 1)) < np.cumsum(pi, 1)[None]).argmax(2)   # (J, H)
            acts = np.repeat(seqs, K * N, axis=0)
            state = np.full(J * K * N, s0)
            done = np.zeros(J * K * N, dtype=bool)
            ret, disc = np.zeros(J * K * N), 1.0
            for t in range(H):
                c = cdf[model, state, acts[:, t]]
                s2 = (c >= self.rng.random((len(c), 1)) * c[:, -1:]).argmax(1)
                s2 = np.where(done, state, s2)
                ret += disc * np.where(done, 0.0, self.reward_vec[s2])
                done |= self.grid.terminal[s2]
                state, disc = s2, disc * self.gamma
            ret += disc * np.where(done, 0.0, self.leaf_value[state])
            scores = cvar_rows(ret.reshape(J, K * N), self.cvar_alpha)
            elite = seqs[np.argpartition(-scores, n_elite - 1)[:n_elite]]
            pi = np.stack([np.bincount(elite[:, t], minlength=A) for t in range(H)]) + ACTION_SMOOTH
            pi /= pi.sum(1, keepdims=True)
        return int(pi[0].argmax())
