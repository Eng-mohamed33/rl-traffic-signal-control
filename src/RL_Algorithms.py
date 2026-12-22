"""Reinforcement-learning agents: DQN (value-based) and PPO (actor-critic, policy gradient).
Pure NumPy implementation (see nn_numpy.py)."""
import pickle
from collections import deque
import numpy as np
from nn_numpy import MLP, Adam, softmax


# ============================================================================ DQN
class DQNAgent:
    """One intersection = one independent DQN learner (own network, own replay buffer)."""
    name = "DQN"

    def __init__(self, obs_dim, n_actions=2, lr=1e-3, gamma=0.95, buffer=20000, batch=64,
                 target_every=200, eps_start=1.0, eps_end=0.05, eps_decay_steps=10000, seed=0):
        self.rng = np.random.default_rng(seed)
        sizes = [obs_dim, 64, 64, n_actions]
        self.q, self.q_t = MLP(sizes, self.rng), MLP(sizes, self.rng)
        self.q_t.copy_from(self.q)
        self.opt = Adam(self.q.params, lr)
        self.buf = deque(maxlen=buffer)
        self.gamma, self.batch, self.target_every = gamma, batch, target_every
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay_steps
        self.n_actions, self.steps, self.updates = n_actions, 0, 0

    @property
    def eps(self):
        f = min(1.0, self.steps / self.eps_decay)
        return self.eps_start + f * (self.eps_end - self.eps_start)

    def act(self, obs, greedy=False):
        if not greedy:
            self.steps += 1
            if self.rng.random() < self.eps:
                return int(self.rng.integers(self.n_actions))
        return int(self.q.forward(obs[None])[0].argmax())

    def store(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, float(done)))

    def learn(self):
        if len(self.buf) < self.batch * 4:
            return None
        idx = self.rng.integers(0, len(self.buf), self.batch)
        s, a, r, s2, d = zip(*[self.buf[i] for i in idx])
        s, s2, a, r, d = np.array(s), np.array(s2), np.array(a), np.array(r), np.array(d)
        q = self.q.forward(s, train=True)
        target = r + self.gamma * (1 - d) * self.q_t.forward(s2).max(1)
        err = q[np.arange(self.batch), a] - target
        # Huber loss gradient wrt the taken action's Q-value
        g = np.clip(err, -1, 1) / self.batch
        dout = np.zeros_like(q)
        dout[np.arange(self.batch), a] = g
        self.opt.step(self.q.backward(dout))
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.q_t.copy_from(self.q)
        return float(np.mean(err ** 2))

    def action_scores(self, X):
        """Per-action scores used by the XAI module (Q-values)."""
        return self.q.forward(np.asarray(X, dtype=float))

    def save(self, path):
        pickle.dump(self.q.state(), open(path, "wb"))

    def load(self, path):
        self.q.load_state(pickle.load(open(path, "rb"))); self.q_t.copy_from(self.q)


# ============================================================================ PPO
class PPOAgent:
    """One intersection = one independent PPO learner (actor-critic, GAE, clipped objective)."""
    name = "PPO"

    def __init__(self, obs_dim, n_actions=2, lr=3e-4, gamma=0.95, lam=0.95, clip=0.2,
                 epochs=6, batch=64, ent_coef=0.01, vf_coef=0.5, seed=0):
        self.rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, 64, 64, n_actions], self.rng)
        self.v = MLP([obs_dim, 64, 64, 1], self.rng)
        self.opt_pi, self.opt_v = Adam(self.pi.params, lr), Adam(self.v.params, lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.batch, self.ent_coef, self.vf_coef = epochs, batch, ent_coef, vf_coef
        self.traj, self._cur = [], self._new()

    @staticmethod
    def _new():
        return dict(s=[], a=[], logp=[], r=[], v=[])

    def act(self, obs, greedy=False):
        logits = self.pi.forward(obs[None])
        p = softmax(logits)[0]
        if greedy:
            return int(p.argmax())
        a = int(self.rng.choice(len(p), p=p))
        self._cur["s"].append(obs); self._cur["a"].append(a)
        self._cur["logp"].append(float(np.log(p[a] + 1e-10)))
        self._cur["v"].append(float(self.v.forward(obs[None])[0, 0]))
        return a

    def store_reward(self, r):
        self._cur["r"].append(r)

    def end_episode(self, last_obs):
        self._cur["last_v"] = float(self.v.forward(last_obs[None])[0, 0])
        self.traj.append(self._cur)
        self._cur = self._new()

    def learn(self):
        S, A, LP, ADV, RET = [], [], [], [], []
        for ep in self.traj:
            r, v = np.array(ep["r"]), np.array(ep["v"] + [ep["last_v"]])
            adv, g = np.zeros_like(r), 0.0
            for t in reversed(range(len(r))):
                delta = r[t] + self.gamma * v[t + 1] - v[t]
                g = delta + self.gamma * self.lam * g
                adv[t] = g
            S += ep["s"]; A += ep["a"]; LP += ep["logp"]; ADV += list(adv); RET += list(adv + v[:-1])
        self.traj = []
        S, A, LP, ADV, RET = map(np.array, (S, A, LP, ADV, RET))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = len(S)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.batch):
                ix = perm[i:i + self.batch]
                m = len(ix)
                # ---- policy (clipped surrogate + entropy bonus)
                logits = self.pi.forward(S[ix], train=True)
                p = softmax(logits)
                logp = np.log(p[np.arange(m), A[ix]] + 1e-10)
                ratio = np.exp(logp - LP[ix])
                adv = ADV[ix]
                unclipped_active = ~(((adv > 0) & (ratio > 1 + self.clip)) | ((adv < 0) & (ratio < 1 - self.clip)))
                # d(-surr)/d logp = -adv*ratio where the unclipped branch is active, else 0
                dlogp = -(adv * ratio * unclipped_active) / m
                onehot = np.zeros_like(p); onehot[np.arange(m), A[ix]] = 1
                dlogits = dlogp[:, None] * (onehot - p)
                # entropy bonus: loss -= ent_coef * H ; dH/dlogits = -p*(logp_all + H)
                lp_all = np.log(p + 1e-10)
                H = -(p * lp_all).sum(1, keepdims=True)
                dlogits += self.ent_coef * (p * (lp_all + H)) / m
                self.opt_pi.step(self.pi.backward(dlogits), clip=0.5)
                # ---- value function
                v = self.v.forward(S[ix], train=True)[:, 0]
                dv = (self.vf_coef * 2 * (v - RET[ix]) / m)[:, None]
                self.opt_v.step(self.v.backward(dv), clip=0.5)

    def action_scores(self, X):
        """Per-action scores used by the XAI module (action probabilities)."""
        return softmax(self.pi.forward(np.asarray(X, dtype=float)))

    def save(self, path):
        pickle.dump(dict(pi=self.pi.state(), v=self.v.state()), open(path, "wb"))

    def load(self, path):
        st = pickle.load(open(path, "rb"))
        if isinstance(st, dict):
            self.pi.load_state(st["pi"]); self.v.load_state(st["v"])
        else:                       # older actor-only files (results_3x3)
            self.pi.load_state(st)
