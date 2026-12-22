"""Environment factory: 'queue' = fast Python queue model, 'sumo' = SUMO via TraCI."""
def make_env(kind, cooperative=False, seed=0, reward='v1'):
    if kind == "sumo":
        from Multi_Agent_System import SumoTrafficEnv
        import os
        return SumoTrafficEnv(cooperative=cooperative, seed=seed, reward=reward, gui=os.environ.get('SUMO_GUI') == '1')
    from Multi_Agent_System_QueueModel import TrafficGridEnv
    return TrafficGridEnv(cooperative=cooperative, seed=seed)

def scenarios(kind):
    if kind == "sumo":
        from Multi_Agent_System import SCENARIOS
    else:
        from Multi_Agent_System_QueueModel import SCENARIOS
    return SCENARIOS
