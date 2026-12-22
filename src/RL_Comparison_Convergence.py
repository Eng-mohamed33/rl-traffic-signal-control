"""Build the result tables and figures (comparison, convergence, execution time)."""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = f"{ROOT}/figures"; os.makedirs(FIG, exist_ok=True)
ORDER = ["Fixed-time", "Actuated (rule-based)", "Random", "DQN (independent)", "DQN (cooperative)",
         "PPO (independent)", "PPO (cooperative)"]
COL = dict(zip(ORDER, ["#888", "#bbb", "#ddd", "#1f77b4", "#6baed6", "#d62728", "#fc9272"]))
SC = ["low", "normal", "peak", "unbalanced"]

raw = pd.read_csv(f"{ROOT}/eval_raw.csv")
# average over evaluation seeds first, then over training seeds (so std = variation between trained policies)
per_run = raw.groupby(["method", "train_seed", "scenario"]).mean(numeric_only=True).reset_index()
agg = per_run.groupby(["method", "scenario"]).agg(
    wait=("avg_wait_per_vehicle", "mean"), wait_sd=("avg_wait_per_vehicle", "std"),
    queue=("avg_queue", "mean"), thr=("throughput", "mean"), ret=("ret", "mean"), ret_sd=("ret", "std"),
    ep_len=("ep_len_steps", "mean"), dec_ms=("decision_ms", "mean")).reset_index()
agg.round(2).to_csv(f"{ROOT}/results_table.csv", index=False)

# ---- markdown table: avg waiting time (s) mean +- sd over trained policies
rows = []
for m in ORDER:
    r = {"Method": m}
    for s in SC:
        x = agg[(agg.method == m) & (agg.scenario == s)].iloc[0]
        r[s] = f"{x.wait:.1f}" + (f" ± {x.wait_sd:.1f}" if not np.isnan(x.wait_sd) else "")
    r["Average"] = f"{agg[agg.method == m].wait.mean():.1f}"
    rows.append(r)
wait_tbl = pd.DataFrame(rows); wait_tbl.to_csv(f"{ROOT}/table_wait.csv", index=False)
rows = []
for m in ORDER:
    r = {"Method": m}
    for s in SC:
        x = agg[(agg.method == m) & (agg.scenario == s)].iloc[0]; r[s] = f"{x.ret:.0f}"
    r["Average"] = f"{agg[agg.method == m].ret.mean():.0f}"
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{ROOT}/table_reward.csv", index=False)
rows = []
for m in ORDER:
    r = {"Method": m}
    for s in SC:
        x = agg[(agg.method == m) & (agg.scenario == s)].iloc[0]; r[s] = f"{x.thr:.0f}"
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{ROOT}/table_throughput.csv", index=False)

# ---- Fig 1: waiting time per scenario
fig, ax = plt.subplots(figsize=(10, 4.4)); w = 0.115
for i, m in enumerate(ORDER):
    v = [agg[(agg.method == m) & (agg.scenario == s)].wait.iloc[0] for s in SC]
    e = [np.nan_to_num(agg[(agg.method == m) & (agg.scenario == s)].wait_sd.iloc[0]) for s in SC]
    ax.bar(np.arange(4) + (i - 3) * w, v, w, yerr=e, label=m, color=COL[m], capsize=2)
ax.set_xticks(range(4)); ax.set_xticklabels(SC); ax.set_ylabel("Avg waiting time per vehicle (s)  ↓ better")
ax.set_title("Waiting time by traffic scenario (mean ± sd over 3 trained policies × 10 test episodes)")
ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(f"{FIG}/fig_waiting_time.png", dpi=140); plt.close(fig)

# ---- Fig 2: avg cumulative reward per scenario
fig, ax = plt.subplots(figsize=(10, 4.4))
for i, m in enumerate(ORDER):
    v = [agg[(agg.method == m) & (agg.scenario == s)].ret.iloc[0] for s in SC]
    ax.bar(np.arange(4) + (i - 3) * w, v, w, label=m, color=COL[m])
ax.set_xticks(range(4)); ax.set_xticklabels(SC); ax.set_ylabel("Avg cumulative reward (higher is better)")
ax.set_title("Average cumulative reward per episode (same un-shaped reward for every method)")
ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(f"{FIG}/fig_reward.png", dpi=140); plt.close(fig)

# ---- Convergence: training curves (avg waiting time per episode, smoothed, mean over seeds)
logs = {}
for p in glob.glob(f"{ROOT}/logs/*.json"):
    t = os.path.basename(p)[:-5]; algo, kind, s = t.split("_")
    name = f"{algo.upper()} ({'cooperative' if kind == 'coop' else 'independent'})"
    logs.setdefault(name, []).append(json.load(open(p)))
def smooth(x, k=30): return pd.Series(x).rolling(k, min_periods=1).mean().values
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
conv_rows = []
for name, L in sorted(logs.items()):
    curves = np.array([smooth([e["wait"] for e in l["log"]]) for l in L])
    n = min(c.shape[0] for c in curves); curves = curves[:, :n]
    mu = curves.mean(0)
    a = ax[0] if name.startswith("DQN") else ax[1]
    a.plot(mu, label=name, color=COL[name]); a.fill_between(range(n), curves.min(0), curves.max(0), color=COL[name], alpha=.15)
    start, final = mu[:20].mean(), mu[-50:].mean()
    target = final + 0.1 * (start - final)
    reach = 29 + int(np.argmax(mu[29:] <= target))   # ignore the noisy first 30-episode window
    conv_rows.append(dict(Method=name, start_wait=round(start, 1), final_wait=round(final, 1),
                          episodes_to_90pct=reach, train_seconds=round(np.mean([l["train_seconds"] for l in L]), 1)))
for a, t in zip(ax, ["DQN", "PPO"]):
    a.set_title(f"{t}: training convergence"); a.set_xlabel("training episode"); a.set_ylabel("avg waiting time (s), 30-ep moving avg")
    a.legend()
fig.tight_layout(); fig.savefig(f"{FIG}/fig_convergence.png", dpi=140); plt.close(fig)
conv = pd.DataFrame(conv_rows); conv.to_csv(f"{ROOT}/table_convergence.csv", index=False)

# ---- Execution time
ex = agg.groupby("method").dec_ms.mean().reindex(ORDER).round(3)
ex.to_csv(f"{ROOT}/table_exec_time.csv")
# ---- Queue time series example (peak) for 4 methods
sys.path.insert(0, os.path.dirname(__file__))
from Multi_Agent_System_QueueModel import TrafficGridEnv
from baselines import FixedTime, Actuated
from Experimental_Evaluation_QueueModel import load_agents, Learned
fig, ax = plt.subplots(figsize=(8, 3.8))
for name, mk, coop in [("Fixed-time", lambda: FixedTime(4), False), ("Actuated (rule-based)", lambda: Actuated(4), False),
                       ("DQN (independent)", lambda: Learned(load_agents("dqn", False, 0, 7), ""), False),
                       ("PPO (independent)", lambda: Learned(load_agents("ppo", False, 0, 7), ""), False)]:
    env = TrafficGridEnv(cooperative=coop, seed=1000); obs = env.reset("peak", seed=1000); pol = mk(); pol.reset(); done = False
    while not done: obs, _, done, _ = env.step(pol.act(obs))
    ax.plot(np.arange(len(env.queue_trace)) * 5, env.queue_trace, label=name, color=COL[name])
ax.set_xlabel("simulated time (s)"); ax.set_ylabel("mean queue per approach (veh)"); ax.set_title("Peak scenario: queue evolution (one test episode)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{FIG}/fig_queue_timeseries.png", dpi=140); plt.close(fig)

print("WAIT TIME (s)\n", wait_tbl.to_string(index=False)); print("\nCONVERGENCE\n", conv.to_string(index=False)); print("\nDECISION MS\n", ex.to_string())
