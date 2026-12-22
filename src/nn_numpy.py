"""Tiny NumPy neural-network toolkit (MLP + Adam) so the project has no deep-learning-framework dependency."""
import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for i, o in zip(sizes[:-1], sizes[1:]):
            self.W.append(rng.normal(0, np.sqrt(2.0 / i), (i, o)))
            self.b.append(np.zeros(o))
        self.params = self.W + self.b
        self._cache = None

    def forward(self, x, train=False):
        a, acts = x, [x]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = np.maximum(z, 0) if k < len(self.W) - 1 else z
            acts.append(a)
        if train:
            self._cache = acts
        return a

    def backward(self, dout):
        """dout: dLoss/dOutput (batch, n_out). Returns gradient list aligned with self.params."""
        acts = self._cache
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for k in reversed(range(len(self.W))):
            gW[k] = acts[k].T @ d
            gb[k] = d.sum(0)
            if k > 0:
                d = (d @ self.W[k].T) * (acts[k] > 0)
        return gW + gb

    def copy_from(self, other):
        for p, q in zip(self.params, other.params):
            p[...] = q

    def state(self):
        return [p.copy() for p in self.params]

    def load_state(self, st):
        for p, q in zip(self.params, st):
            p[...] = q


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads, clip=5.0):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads))
        scale = min(1.0, clip / (norm + 1e-8))
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            g = g * scale
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
