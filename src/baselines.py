"""Non-learning controllers used as baselines."""
import numpy as np


class FixedTime:
    """Alternate NS / EW every `green` seconds (classic pre-timed plan)."""
    name = "Fixed-time"

    def __init__(self, n_agents, dt=5, green=30):
        self.n, self.steps = n_agents, max(1, green // dt)
        self.k = 0

    def reset(self):
        self.k = 0

    def act(self, obs):
        ph = (self.k // self.steps) % 2
        self.k += 1
        return [ph] * self.n


class Actuated:
    """Rule-based actuated control: serve the phase with the larger queue, min green 10 s."""
    name = "Actuated (rule-based)"

    def __init__(self, n_agents, min_green=10):
        self.n, self.min_green = n_agents, min_green

    def reset(self):
        pass

    def act(self, obs):
        acts = []
        for o in obs:
            q = o[:4] * 30
            ns, ew = q[0] + q[2], q[1] + q[3]
            cur = int(o[5] > 0.5)
            tip = o[6] * 30
            want = int(ew > ns)
            acts.append(cur if tip < self.min_green else want)
        return acts


class RandomPolicy:
    name = "Random"

    def __init__(self, n_agents, seed=0):
        self.n, self.rng = n_agents, np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        return list(self.rng.integers(0, 2, self.n))
