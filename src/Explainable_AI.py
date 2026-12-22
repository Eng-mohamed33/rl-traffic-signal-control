"""Explainable-AI module: explains the decisions of the trained agents.

Method 1 - SHAP (KernelExplainer, model-agnostic): contribution of every state feature to the
           agent's preference for 'switch to EW phase' over 'switch to NS phase'.
Method 2 - Rule-based explanation: a shallow decision tree distilled from the agent's policy
           (surrogate model) -> human-readable IF/THEN rules + fidelity (agreement with agent).
Method 3 - Counterfactual explanation: smallest change of one feature that flips the decision.
Also: a natural-language sentence for individual decisions generated from the SHAP values.
"""
import os, sys, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.tree import DecisionTreeClassifier, export_text
sys.path.insert(0, os.path.dirname(__file__))
from envs import make_env, scenarios
from RL_Algorithms import DQNAgent, PPOAgent
KIND = os.environ.get("ENV_KIND", "queue")           # "queue" (fast model) or "sumo"
SCENARIOS = scenarios(KIND)
ROOT = os.path.join(os.path.dirname(__file__), "..", "results_sumo_final" if KIND == "sumo" else "results")


def load_agents(algo, coop, seed, obs_dim):
    cls = DQNAgent if algo == "dqn" else PPOAgent
    out = []
    for i in range(4):
        a = cls(obs_dim); a.load(f"{ROOT}/models/{algo}_{'coop' if coop else 'indep'}_s{seed}_agent{i}.pkl"); out.append(a)
    return out

FIG = f"{ROOT}/figures"


def collect_states(agents, coop, n_eps=6, seed=500):
    """Roll out the trained agents and record (state, action) pairs of agent 0 (+ all agents)."""
    env = make_env(KIND, coop, seed)
    X, A, owner = [], [], []
    for i, sc in enumerate(list(SCENARIOS) * (n_eps // 4 + 1)):
        if i >= n_eps: break
        obs = env.reset(sc, seed=seed + i); done = False
        while not done:
            acts = [a.act(o, greedy=True) for a, o in zip(agents, obs)]
            for k, (o, a) in enumerate(zip(obs, acts)):
                X.append(o); A.append(a); owner.append(k)
            obs, _, done, _ = env.step(acts)
    return np.array(X), np.array(A), np.array(owner)


def preference_fn(agent):
    """score = P(EW) - P(NS)  (PPO)  or  Q(EW) - Q(NS)  (DQN): positive => agent prefers EW green."""
    return lambda X: (lambda s: s[:, 1] - s[:, 0])(agent.action_scores(X))


def shap_explain(agent, X, names, title, fname, n_explain=80, n_bg=40, seed=0):
    rng = np.random.default_rng(seed)
    bg = X[rng.choice(len(X), n_bg, replace=False)]
    pts = X[rng.choice(len(X), n_explain, replace=False)]
    expl = shap.KernelExplainer(preference_fn(agent), bg)
    sv = expl.shap_values(pts, nsamples=200, silent=True)
    imp = np.abs(sv).mean(0)
    order = np.argsort(imp)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].barh(np.array(names)[order], imp[order], color="#2a6fbb")
    ax[0].set_title("Global importance: mean |SHAP|"); ax[0].set_xlabel("mean |SHAP value|")
    # beeswarm-style scatter
    for j, f in enumerate(order):
        v = pts[:, f]; c = (v - v.min()) / (v.max() - v.min() + 1e-9)
        ax[1].scatter(sv[:, f], np.full(len(sv), j) + rng.normal(0, 0.06, len(sv)), c=c, cmap="coolwarm", s=10)
    ax[1].set_yticks(range(len(order))); ax[1].set_yticklabels(np.array(names)[order])
    ax[1].axvline(0, color="k", lw=0.6); ax[1].set_title("Effect on decision (red = high feature value)")
    ax[1].set_xlabel("SHAP value  (>0 pushes toward EW green)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(f"{FIG}/{fname}", dpi=140); plt.close(fig)
    return dict(zip(names, imp.round(4).tolist())), expl, sv, pts


def sentence(x, action, sv_row, names, top=3):
    """Turn the SHAP values of ONE decision into a plain-language sentence.
    SHAP values are relative to a 'typical' state: a positive value pushes the agent toward EW green,
    a negative value toward NS green. The two phase indicator features are merged into one reason."""
    contrib = {}
    for j, n in enumerate(names):
        if n in ("phase_NS", "phase_EW"):
            contrib["phase"] = contrib.get("phase", 0.0) + sv_row[j]
        else:
            contrib[n] = sv_row[j]
    val = dict(zip(names, x))
    def describe(n):
        if n == "phase":
            return f"the signal is currently {'EW' if val['phase_EW'] > 0.5 else 'NS'}"
        if n == "time_in_phase":
            return f"the current phase has run {val[n]*30:.0f}s or more" if val[n] >= 1 else f"the current phase has run {val[n]*30:.0f}s"
        if n.startswith("neighbour_phase_"):
            d, v = n.split("_")[-1], val[n]
            return "no neighbour" if v == 0.5 else f"the neighbour to the {d} is giving {'EW' if v > 0.5 else 'NS'} green"
        if n.startswith("upstream_q_"):
            return f"{val[n]*30:.0f} vehicle(s) queued upstream on the {n.split('_')[-1]} approach"
        return f"the {n.replace('queue_', '')} queue has {val[n]*30:.0f} vehicle(s)"
    sign = 1 if action else -1
    ranked = sorted(contrib, key=lambda k: -abs(contrib[k]))
    pro = [describe(n) for n in ranked if contrib[n] * sign > 0][:top]
    con = [describe(n) for n in ranked if contrib[n] * sign < 0][:2]
    text = f"Chose {'EW' if action else 'NS'} green. Supporting: " + ("; ".join(pro) or "no single feature") + "."
    if con:
        text += " Against: " + "; ".join(con) + "."
    return text


def surrogate_rules(agent, X, names, max_depth=3):
    y = agent.action_scores(X).argmax(1)
    scale = np.array([30.0 if n.startswith(("queue", "upstream", "time")) else 1.0 for n in names])
    Xs = X * scale                       # queues in vehicles, time-in-phase in seconds
    idx = np.random.default_rng(0).permutation(len(Xs)); cut = int(0.7 * len(Xs)); tr, te = idx[:cut], idx[cut:]
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20, random_state=0).fit(Xs[tr], y[tr])
    fid = float((tree.predict(Xs[te]) == y[te]).mean())                 # fidelity on held-out states
    base = float(max(y[te].mean(), 1 - y[te].mean()))                   # always-majority-action baseline
    txt = export_text(tree, feature_names=list(names), decimals=1)
    txt = txt.replace("class: 0", "-> NS green").replace("class: 1", "-> EW green")
    return txt, fid, base


def counterfactual(agent, x, names, feats=None, steps=60):
    """Smallest scaling of ONE queue feature that flips the agent's decision."""
    base = int(agent.action_scores(x[None]).argmax())
    best = None
    for j, n in enumerate(names):
        if not n.startswith("queue"): continue
        for sign in (+1, -1):
            for k in range(1, steps + 1):
                z = x.copy(); z[j] = np.clip(x[j] + sign * k * (1 / 30), 0, 1.5)
                if int(agent.action_scores(z[None]).argmax()) != base:
                    cand = (k, n, sign)
                    if best is None or k < best[0]: best = cand
                    break
    if best is None: return base, None
    k, n, sign = best
    return base, f"Decision would flip to {'NS' if base else 'EW'} if {n} {'rose' if sign>0 else 'dropped'} by {k} vehicle(s)."


def main():
    out = {}
    lines = []
    for algo in ("dqn", "ppo"):
        for coop in (False, True):
            tag = f"{algo}_{'coop' if coop else 'indep'}_s0"
            if not os.path.exists(f"{ROOT}/models/{tag}_agent0.pkl"): continue
            agents = load_agents(algo, coop, 0, 15 if coop else 7)
            env = make_env(KIND, coop); names = env.feature_names()
            X, A, owner = collect_states(agents, coop)
            ag = agents[0]; X0 = X[owner == 0]
            X0 = X0[X0[:, names.index("time_in_phase")] >= 0.5 - 1e-6]   # only states where a switch is allowed (>= 15 s)
            label = f"{algo.upper()} ({'cooperative' if coop else 'independent'}) - agent 0"
            imp, expl, sv, pts = shap_explain(ag, X0, names, f"SHAP: {label}", f"shap_{tag}.png")
            rules, fid, base = surrogate_rules(ag, X0, names)
            out[tag] = dict(shap_importance=imp, surrogate_fidelity=fid, majority_baseline=base)
            lines.append(f"==== {label} ====\nTop SHAP features: " +
                         ", ".join(f"{k} ({v})" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:4]))
            lines.append(f"Surrogate decision-tree fidelity (held-out): {fid:.3f}  | majority-action baseline: {base:.3f}\n{rules}")
            # example explanations of real decisions (a clear NS-vs-EW demand situation)
            ex_idx = np.argsort(-np.abs(sv).sum(1))[:3]
            for e in ex_idx:
                a = int(ag.action_scores(pts[e][None]).argmax())
                lines.append("Example: " + sentence(pts[e], a, sv[e], names))
                _, cf = counterfactual(ag, pts[e], names)
                lines.append("   Counterfactual: " + (cf or "no single-queue change flips this decision."))
            lines.append("")
    open(f"{ROOT}/xai_report.txt", "w").write("\n".join(lines))
    json.dump(out, open(f"{ROOT}/xai_summary.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
