"""
Multi-intersection traffic-signal environment (store-and-forward / queue-based model).

Each intersection is an AGENT. The network is an R x C grid of 4-way intersections.
Vehicles enter from the boundary, queue at an approach, are discharged while that
approach has green, and move to the next intersection (or leave the network).
Spill-back is modelled: a vehicle cannot be discharged into a full downstream queue,
so neighbouring intersections really do influence each other (a reason to cooperate).

Travel directions : 0=N (moving north), 1=E, 2=S, 3=W
Phases            : 0 = North-South green, 1 = East-West green
Action (per agent): 0 = select NS phase, 1 = select EW phase
                    (changing phase costs YELLOW seconds of lost time)
"""
from collections import deque
import numpy as np

DIRS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}   # (d_row, d_col) of travel
PHASE_OF_DIR = {0: 0, 2: 0, 1: 1, 3: 1}                  # which phase serves a direction

SCENARIOS = {
    # arrival probability per second on every boundary entry, split NS / EW
    "low":        dict(ns=0.08, ew=0.08),
    "normal":     dict(ns=0.15, ew=0.15),
    "peak":       dict(ns=0.23, ew=0.23),
    "unbalanced": dict(ns=0.28, ew=0.08),
}


class TrafficGridEnv:
    def __init__(self, rows=2, cols=2, dt=5, yellow=2, horizon=600, cap=30,
                 sat_headway=2, p_straight=0.7, cooperative=False, seed=0, min_phase=15):
        self.min_phase = min_phase      # s a phase (incl. yellow) must last before it may change
        self.R, self.C = rows, cols
        self.n_agents = rows * cols
        self.dt, self.yellow, self.horizon = dt, yellow, horizon
        self.cap, self.sat_headway = cap, sat_headway
        self.p_straight = p_straight
        self.cooperative = cooperative
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 15 if cooperative else 7
        self.n_actions = 2
        self.scenario = "normal"
        self.rates = SCENARIOS["normal"]

    # ------------------------------------------------------------------ helpers
    def idx(self, r, c):
        return r * self.C + c

    def reset(self, scenario="normal", seed=None, jitter=0.0):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.scenario = scenario
        base = SCENARIOS[scenario]
        j = 1 + jitter * (self.rng.random() * 2 - 1)
        self.rates = dict(ns=base["ns"] * j, ew=base["ew"] * j)
        # queues[agent][direction] = deque of network-entry times
        self.queues = [[deque() for _ in range(4)] for _ in range(self.n_agents)]
        self.phase = np.zeros(self.n_agents, dtype=int)
        self.time_in_phase = np.zeros(self.n_agents, dtype=int)   # seconds
        self.yellow_left = np.zeros(self.n_agents, dtype=int)
        self.t = 0
        self.generated = 0
        self.exited = 0
        self.wait_sec = 0.0            # total vehicle-seconds spent queued
        self.travel_times = []
        self.queue_trace = []          # network-wide mean queue per decision step
        self.blocked_events = 0
        self.last_discharge = np.zeros((self.n_agents, 4))
        return self.observe()

    # ------------------------------------------------------------- observations
    def local_queue(self, a):
        return np.array([len(q) for q in self.queues[a]], dtype=float)

    def observe(self):
        obs = []
        for a in range(self.n_agents):
            q = np.minimum(self.local_queue(a) / self.cap, 1.5)
            ph = np.eye(2)[self.phase[a]]
            tip = [min(self.time_in_phase[a] / 30.0, 1.0)]
            o = [q, ph, tip]
            if self.cooperative:
                r, c = divmod(a, self.C)
                up_q, nb_ph = [], []
                for d in range(4):
                    # the neighbour that feeds my approach 'd' lies opposite to travel direction d
                    dr, dc = DIRS[d]
                    nr, nc = r - dr, c - dc
                    if 0 <= nr < self.R and 0 <= nc < self.C:
                        n = self.idx(nr, nc)
                        up_q.append(min(len(self.queues[n][d]) / self.cap, 1.5))  # traffic about to reach me
                        nb_ph.append(float(self.phase[n]))
                    else:
                        up_q.append(0.0)
                        nb_ph.append(0.5)
                o += [np.array(up_q), np.array(nb_ph)]
            obs.append(np.concatenate([np.atleast_1d(x) for x in o]).astype(np.float32))
        return obs

    def feature_names(self):
        names = [f"queue_{n}" for n in ["N", "E", "S", "W"]] + ["phase_NS", "phase_EW", "time_in_phase"]
        if self.cooperative:
            names += [f"upstream_q_{n}" for n in ["N", "E", "S", "W"]]
            names += [f"neighbour_phase_{n}" for n in ["N", "E", "S", "W"]]
        return names

    # ------------------------------------------------------------------ dynamics
    def _arrivals(self):
        for r in range(self.R):
            for c in range(self.C):
                a = self.idx(r, c)
                for d in range(4):
                    dr, dc = DIRS[d]
                    pr, pc = r - dr, c - dc               # where a vehicle moving in direction d came from
                    if not (0 <= pr < self.R and 0 <= pc < self.C):   # boundary entry
                        p = self.rates["ns"] if PHASE_OF_DIR[d] == 0 else self.rates["ew"]
                        if self.rng.random() < p:
                            self.queues[a][d].append(self.t)
                            self.generated += 1

    def _discharge(self, a):
        d_served = [d for d in range(4) if PHASE_OF_DIR[d] == self.phase[a]]
        r, c = divmod(a, self.C)
        for d in d_served:
            q = self.queues[a][d]
            if not q or (self.t % self.sat_headway) != 0:
                continue
            u = self.rng.random()
            if u < self.p_straight:
                nd = d
            elif u < (1 + self.p_straight) / 2:
                nd = (d + 1) % 4
            else:
                nd = (d - 1) % 4
            dr, dc = DIRS[nd]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.R and 0 <= nc < self.C:
                n = self.idx(nr, nc)
                if len(self.queues[n][nd]) >= self.cap:          # spill-back
                    self.blocked_events += 1
                    continue
                self.queues[n][nd].append(q.popleft())
            else:                                                 # leaves the network
                self.travel_times.append(self.t - q.popleft())
                self.exited += 1
            self.last_discharge[a, d] += 1

    def step(self, actions):
        self.last_discharge[:] = 0
        for a, act in enumerate(actions):
            if act != self.phase[a] and self.time_in_phase[a] >= self.min_phase:
                self.phase[a] = act
                self.yellow_left[a] = self.yellow
                self.time_in_phase[a] = 0
        for _ in range(self.dt):
            self._arrivals()
            for a in range(self.n_agents):
                if self.yellow_left[a] > 0:
                    self.yellow_left[a] -= 1
                else:
                    self._discharge(a)
                self.time_in_phase[a] += 1
            self.wait_sec += sum(len(q) for qs in self.queues for q in qs)
            self.t += 1
        # rewards -------------------------------------------------------------
        local = np.array([-self.local_queue(a).sum() / 10.0 for a in range(self.n_agents)])
        self.local_rew = local      # un-shaped reward, comparable across all methods
        if self.cooperative:        # own reward + half of the neighbours' mean reward
            rew = np.zeros(self.n_agents)
            for a in range(self.n_agents):
                r, c = divmod(a, self.C)
                nbs = [self.idx(r + dr, c + dc) for dr, dc in DIRS.values()
                       if 0 <= r + dr < self.R and 0 <= c + dc < self.C]
                rew[a] = local[a] + 0.5 * np.mean(local[nbs])
        else:
            rew = local
        total_q = sum(len(q) for qs in self.queues for q in qs)
        self.queue_trace.append(total_q / (self.n_agents * 4))
        done = self.t >= self.horizon
        return self.observe(), rew, done, {}

    # ------------------------------------------------------------------ metrics
    def metrics(self):
        gen = max(self.generated, 1)
        return dict(
            avg_wait_per_vehicle=self.wait_sec / gen,            # seconds
            avg_queue=float(np.mean(self.queue_trace)),          # vehicles per approach
            max_queue=float(np.max(self.queue_trace)),
            throughput=self.exited,                              # vehicles that left the network
            generated=self.generated,
            avg_travel_time=float(np.mean(self.travel_times)) if self.travel_times else 0.0,
            blocked=self.blocked_events,
        )
