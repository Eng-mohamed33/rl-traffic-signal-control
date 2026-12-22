# Explainable Multi-Agent RL for Adaptive Traffic Signal Control

2x2 grid, one agent per intersection. DQN and PPO (NumPy, from scratch), independent and cooperative,
compared with fixed-time, actuated and random control; explained with SHAP, a surrogate decision tree and counterfactuals.
All 2x2 controllers share a 15 s minimum phase (including yellow).

## Run
    pip install -r requirements.txt
    cd src
    python Experimental_Evaluation.py fixed fixed15 actuated random dqn_coop_s0 ppo_coop_s0   # evaluate saved models
    python Results_Analysis.py                                                          # tables and figures
    ENV_KIND=sumo python Explainable_AI.py                                                     # explanations
    ENV_KIND=sumo python Final_System.py --algo dqn --coop 1 --scenario unbalanced          # live demo (add --gui)
    ./run_all.sh                                                                    # retrain everything (about 45 min)

## Layout
- src/: Multi_Agent_System_QueueModel.py (queue model), Multi_Agent_System.py, RL_Algorithms.py, train*.py, evaluate*.py, analyze*.py, Explainable_AI.py, Final_System.py
- results/: queue-model pre-training (3 seeds)
- results_sumo_final/: FINAL results in SUMO (3 seeds, 150 fine-tuning episodes, warm start)
- results_3x3/: supplementary 9-agent experiment from the earlier code version (no minimum phase, 2 seeds)
- docs/: Phase 1 proposal and final report
