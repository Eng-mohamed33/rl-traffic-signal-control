"""
SUMO version of the traffic environment (same interface as env.TrafficGridEnv, so DQN / PPO agents,
training, evaluation and XAI code are reused unchanged).

Network  : 2x2 grid of signalised 4-way intersections, 200 m links, one lane per direction, built by
           netgenerate (../sumo_net/grid.net.xml).  Vehicles: SUMO default car-following (Krauss).
Each intersection = one agent. Action 0 = North-South green, 1 = East-West green (3 s yellow when switching).
State / reward definitions are identical to the queue model (queues = halting vehicles on each approach).
"""
import os, sys, subprocess, socket
import numpy as np

def _find_sumo_home():
    """SUMO_HOME from the environment if valid, otherwise from the pip package `eclipse-sumo` (works on Windows/Mac/Linux)."""
    env_home = os.environ.get("SUMO_HOME")
    if env_home and os.path.isdir(os.path.join(env_home, "bin")):
        return env_home
    try:
        import sumo as _pkg
        return _pkg.SUMO_HOME
    except Exception:
        return env_home or ""


SUMO_HOME = _find_sumo_home()
os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.append(os.path.join(SUMO_HOME, "tools"))
import traci, traci.constants as tc
import sumolib

NET = os.path.join(os.path.dirname(__file__), "..", "sumo_net", "grid.net.xml")
_EXE = ".exe" if os.name == "nt" else ""
SUMO_BIN = os.path.join(SUMO_HOME, "bin", "sumo" + _EXE)

# agents in row-major order of the picture: (0,0)=A1 (0,1)=B1 (1,0)=A0 (1,1)=B0   (north is up)
JUNCTIONS = ["A1", "B1", "A0", "B0"]
POS = {"A1": (0, 0), "B1": (0, 1), "A0": (1, 0), "B0": (1, 1)}
# incoming edge of each junction by travel direction: 0 = moving N, 1 = E, 2 = S, 3 = W
IN_EDGE = {
    "A0": ["bottom0A0", "left0A0", "A1A0", "B0A0"],
    "A1": ["A0A1", "left1A1", "top0A1", "B1A1"],
    "B0": ["bottom1B0", "A0B0", "B1B0", "right0B0"],
    "B1": ["B0B1", "A1B1", "top1B1", "right1B1"],
}
# boundary entry edges and the travel direction of vehicles on them
ENTRIES = {"bottom0A0": 0, "bottom1B0": 0, "left0A0": 1, "left1A1": 1,
           "top0A1": 2, "top1B1": 2, "right0B0": 3, "right1B1": 3}

SCENARIOS = {   # Bernoulli arrival probability per second on every entry (NS vs EW entries)
    "low":        dict(ns=0.06, ew=0.06),
    "normal":     dict(ns=0.10, ew=0.10),
    "peak":       dict(ns=0.15, ew=0.15),
    "unbalanced": dict(ns=0.20, ew=0.05),
}
NS_GREEN, NS_YELLOW, EW_GREEN, EW_YELLOW = 0, 1, 2, 3


def _free_port():
    s = socket.socket(); s.bind(("", 0)); p = s.getsockname()[1]; s.close(); return p


class SumoTrafficEnv:
    def __init__(self, dt=5, yellow=3, horizon=600, cap=30, cooperative=False, seed=0, p_straight=0.7, gui=False, reward='v1', min_phase=15):
        self.min_phase = min_phase      # s a phase (incl. yellow) must last before it may change
        self.n_agents, self.R, self.C = 4, 2, 2
        self.dt, self.yellow, self.horizon, self.cap = dt, yellow, horizon, cap
        self.cooperative, self.p_straight, self.gui = cooperative, p_straight, gui
        self.reward_kind = reward     # 'v1' = approach queues; 'v2' = approach queues + entry backlog (vehicles that cannot enter)
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 15 if cooperative else 7
        self.n_actions = 2
        self.net = sumolib.net.readNet(NET)
        self._routes = self._enumerate_routes()
        self.conn = None
        self.label = f"sumo{os.getpid()}_{id(self)}"
        # neighbour behind each approach (the junction whose outgoing link feeds my incoming edge)
        self.upstream = {}
        for j in JUNCTIONS:
            for d, e in enumerate(IN_EDGE[j]):
                frm = self.net.getEdge(e).getFromNode().getID()
                self.upstream[(j, d)] = frm if frm in JUNCTIONS else None
        self.scenario, self.rates = "normal", SCENARIOS["normal"]

    # ---------------------------------------------------------------- routes
    def _heading(self, e):
        (x1, y1), (x2, y2) = self.net.getEdge(e).getFromNode().getCoord(), self.net.getEdge(e).getToNode().getCoord()
        dx, dy = x2 - x1, y2 - y1
        return int(round(np.degrees(np.arctan2(dx, dy)) / 90)) % 4   # 0=N 1=E 2=S 3=W

    def _enumerate_routes(self):
        """For each entry edge: list of (edge list, probability) using 70% straight / 15% left / 15% right."""
        out = {}
        for entry in ENTRIES:
            paths = []
            def walk(path, p):
                last = self.net.getEdge(path[-1])
                if last.getToNode().getID() not in JUNCTIONS:
                    paths.append((path, p)); return
                h = self._heading(path[-1])
                visited = {self.net.getEdge(x).getToNode().getID() for x in path}
                for nxt in last.getOutgoing():
                    if nxt.getToNode().getID() == last.getFromNode().getID(): continue   # no U-turn
                    if nxt.getToNode().getID() in visited: continue                       # no loops
                    nh = self._heading(nxt.getID()); turn = (nh - h) % 4
                    pr = self.p_straight if turn == 0 else (1 - self.p_straight) / 2
                    walk(path + [nxt.getID()], p * pr)
            walk([entry], 1.0)
            tot = sum(p for _, p in paths)
            out[entry] = [(pth, p / tot) for pth, p in paths]
        return out

    # ------------------------------------------------------------------ sumo
    def _start(self, seed):
        if self.conn is not None:
            try: self.conn.close()
            except Exception: pass
        binary = os.path.join(SUMO_HOME, "bin", "sumo-gui" + _EXE) if self.gui else SUMO_BIN
        fancy = self.gui or os.environ.get("SUMO_FANCY") == "1"      # cosmetic vehicle types, same dynamics
        self._fancy = fancy
        net_dir = os.path.dirname(NET)
        extra = ["-a", os.path.join(net_dir, "vtypes_gui.add.xml")] if fancy and os.path.exists(os.path.join(net_dir, "vtypes_gui.add.xml")) else []
        if self.gui and os.path.exists(os.path.join(net_dir, "realistic.view.xml")):
            extra += ["--gui-settings-file", os.path.join(net_dir, "realistic.view.xml")]
        cmd = [binary, "-n", NET] + extra + (["--start", "true", "--delay", os.environ.get("SUMO_GUI_DELAY", "60")] if self.gui else []) + [
               "--no-step-log", "true", "--no-warnings", "true", "--seed", str(seed), "--step-length", "1",
               "--time-to-teleport", "-1", "--quit-on-end", "true"]
        traci.start(cmd, label=self.label)
        self.conn = traci.getConnection(self.label)
        for k, (entry, lst) in enumerate(self._routes.items()):
            for i, (pth, _) in enumerate(lst):
                self.conn.route.add(f"r_{entry}_{i}", pth)
        self._all_edges = [e.getID() for e in self.net.getEdges()]
        for e in self._all_edges:
            self.conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER, tc.LAST_STEP_VEHICLE_NUMBER])

    def close(self):
        if self.conn is not None:
            try: self.conn.close()
            except Exception: pass
            self.conn = None

    def reset(self, scenario="normal", seed=None, jitter=0.0):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.scenario = scenario
        base = SCENARIOS[scenario]
        j = 1 + jitter * (self.rng.random() * 2 - 1)
        self.rates = dict(ns=base["ns"] * j, ew=base["ew"] * j)
        self._start(int(self.rng.integers(1e6)))
        self.phase = np.zeros(self.n_agents, dtype=int)
        self.time_in_phase = np.zeros(self.n_agents, dtype=int)
        for j_id in JUNCTIONS:
            self.conn.trafficlight.setPhase(j_id, NS_GREEN); self.conn.trafficlight.setPhaseDuration(j_id, 1e6)
        self.t, self.generated, self.exited, self.wait_sec = 0, 0, 0, 0.0
        self.depart_time, self.travel_times, self.queue_trace = {}, [], []
        self.blocked_events, self._vid = 0, 0
        self._spawned = {}
        self._vt_ids = ['car_red', 'car_blue', 'car_white', 'car_silver', 'car_black', 'car_yellow', 'car_green']
        self._vt_rng = np.random.default_rng(12345)       # separate stream: cosmetic choice never changes the traffic
        self._halt = {e: 0 for j in JUNCTIONS for e in IN_EDGE[j]}
        self._read_subscriptions()
        return self.observe()

    # ------------------------------------------------------------- observation
    def _read_subscriptions(self):
        res = self.conn.edge.getAllSubscriptionResults()
        for e in self._halt:
            self._halt[e] = res.get(e, {}).get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0)
        # every stopped vehicle in the whole network (incl. links between junctions)
        self._halt_total = sum(r.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0) for r in res.values())

    def local_queue(self, a):
        return np.array([self._halt[e] for e in IN_EDGE[JUNCTIONS[a]]], dtype=float)

    def observe(self):
        obs = []
        for a, j in enumerate(JUNCTIONS):
            q = np.minimum(self.local_queue(a) / self.cap, 1.5)
            o = [q, np.eye(2)[self.phase[a]], [min(self.time_in_phase[a] / 30.0, 1.0)]]
            if self.cooperative:
                up_q, nb_ph = [], []
                for d in range(4):
                    n = self.upstream[(j, d)]
                    if n is None:
                        up_q.append(0.0); nb_ph.append(0.5)
                    else:
                        na = JUNCTIONS.index(n)
                        up_q.append(min(self._halt[IN_EDGE[n][d]] / self.cap, 1.5)); nb_ph.append(float(self.phase[na]))
                o += [np.array(up_q), np.array(nb_ph)]
            obs.append(np.concatenate([np.atleast_1d(x) for x in o]).astype(np.float32))
        return obs

    def feature_names(self):
        names = [f"queue_{n}" for n in ["N", "E", "S", "W"]] + ["phase_NS", "phase_EW", "time_in_phase"]
        if self.cooperative:
            names += [f"upstream_q_{n}" for n in ["N", "E", "S", "W"]] + [f"neighbour_phase_{n}" for n in ["N", "E", "S", "W"]]
        return names

    # ---------------------------------------------------------------- dynamics
    def _spawn(self):
        for entry, d in ENTRIES.items():
            p = self.rates["ns"] if d in (0, 2) else self.rates["ew"]
            if self.rng.random() < p:
                lst = self._routes[entry]
                i = self.rng.choice(len(lst), p=[q for _, q in lst])
                vid = f"v{self._vid}"; self._vid += 1
                kw = {}
                if getattr(self, "_fancy", False):
                    kw["typeID"] = self._vt_ids[int(self._vt_rng.integers(len(self._vt_ids)))]
                self.conn.vehicle.add(vid, f"r_{entry}_{i}", departSpeed="max", departLane="best", **kw)
                self._spawned[vid] = entry
                self.generated += 1

    def step(self, actions):
        tl = self.conn.trafficlight
        # switching: yellow for `yellow` seconds, then the new green
        switching = []
        self._switched = np.zeros(self.n_agents)
        for a, act in enumerate(actions):
            if act != self.phase[a] and self.time_in_phase[a] >= self.min_phase:
                switching.append(a); self._switched[a] = 1.0
                tl.setPhase(JUNCTIONS[a], NS_YELLOW if self.phase[a] == 0 else EW_YELLOW)
                self.phase[a] = act; self.time_in_phase[a] = 0
        for s in range(self.dt):
            if s == self.yellow:
                for a in switching:
                    tl.setPhase(JUNCTIONS[a], NS_GREEN if self.phase[a] == 0 else EW_GREEN)
                    tl.setPhaseDuration(JUNCTIONS[a], 1e6)
            self._spawn()
            self.conn.simulationStep()
            for vid in self.conn.simulation.getDepartedIDList():
                self.depart_time[vid] = self.t
                self._spawned.pop(vid, None)
            for vid in self.conn.simulation.getArrivedIDList():
                self.exited += 1
                if vid in self.depart_time: self.travel_times.append(self.t - self.depart_time.pop(vid))
            self._read_subscriptions()
            # vehicle-seconds lost waiting = stopped vehicles anywhere in the network + vehicles that
            # could not yet enter because the entry road is full (insertion backlog)
            self.wait_sec += self._halt_total + len(self.conn.simulation.getPendingVehicles())
            self.t += 1
            self.time_in_phase += 1
        if switching and self.dt <= self.yellow:   # safety if dt <= yellow
            for a in switching:
                tl.setPhase(JUNCTIONS[a], NS_GREEN if self.phase[a] == 0 else EW_GREEN)
        local = np.array([-self.local_queue(a).sum() / 10.0 for a in range(self.n_agents)])
        self.local_rew = local          # v1 reward: always used for evaluation so methods stay comparable
        if self.reward_kind in ("v2", "v3"):
            backlog = np.zeros(self.n_agents)
            for entry in self._spawned.values():
                for a, j in enumerate(JUNCTIONS):
                    if entry in IN_EDGE[j]: backlog[a] += 1
            local = local - backlog / 10.0
            if self.reward_kind == "v3":      # v2 + penalty for changing phase (each change wastes yellow time)
                local = local - 1.0 * self._switched
        if self.cooperative:
            rew = np.zeros(self.n_agents)
            for a, j in enumerate(JUNCTIONS):
                nbs = {self.upstream[(j, d)] for d in range(4)} - {None}
                nbs |= {k for k in JUNCTIONS if any(self.upstream[(k, d)] == j for d in range(4))}
                idx = [JUNCTIONS.index(n) for n in nbs]
                rew[a] = local[a] + 0.5 * np.mean(local[idx]) if idx else local[a]
        else:
            rew = local
        self.queue_trace.append(sum(self._halt.values()) / 16.0)
        done = self.t >= self.horizon
        if done:
            if self.gui: input("Press Enter to close the SUMO window...")
            self.close()
        return self.observe() if not done else self._final_obs(), rew, done, {}

    def _final_obs(self):
        return self.observe()

    def metrics(self):
        gen = max(self.generated, 1)
        return dict(avg_wait_per_vehicle=self.wait_sec / gen, avg_queue=float(np.mean(self.queue_trace)),
                    max_queue=float(np.max(self.queue_trace)), throughput=self.exited, generated=self.generated,
                    avg_travel_time=float(np.mean(self.travel_times)) if self.travel_times else 0.0, blocked=0)
