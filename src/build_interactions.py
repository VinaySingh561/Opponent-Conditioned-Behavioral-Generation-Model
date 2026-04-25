from collections import defaultdict
import json
from pathlib import Path
import numpy as np

FEATURE_KEYS = [
    "fork","double_attack","discovered_attack","skewer","pin","xray","overload","sacrifice",
    "threat_reduced","piece_escaped","interposed","defensive_capture","king_safety",
    "prophylaxis","fortress","simplification","king_activity","space","outpost","open_file"
]

def behavior_to_vec(b):
    return np.array([b.get(k,0) for k in FEATURE_KEYS], dtype=float)

def build_interactions(folder):
    interactions = defaultdict(list)
    player_baseline = defaultdict(list)

    # collect baselines
    for f in Path(folder).glob("*.json"):
        games = json.load(open(f))
        for g in games:
            player_baseline[g["white_player"]].append(behavior_to_vec(g["white_behavior"]))
            player_baseline[g["black_player"]].append(behavior_to_vec(g["black_behavior"]))

    baseline_mean = {p: np.mean(v, axis=0) for p,v in player_baseline.items() if len(v)}

    # compute deltas
    for f in Path(folder).glob("*.json"):
        games = json.load(open(f))
        for g in games:
            w,b = g["white_player"], g["black_player"]
            w_vec = behavior_to_vec(g["white_behavior"])
            b_vec = behavior_to_vec(g["black_behavior"])

            interactions[f"{w}__{b}"].append({
                "delta_white": (w_vec - baseline_mean[w]).tolist(),
                "delta_black": (b_vec - baseline_mean[b]).tolist()
            })

    json.dump(interactions, open("data/interactions.json","w"), indent=2)
