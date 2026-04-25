import json, torch
from torch.utils.data import Dataset
import numpy as np

FEATURE_KEYS = [
 "fork","double_attack","discovered_attack","skewer","pin","xray","overload","sacrifice",
 "threat_reduced","piece_escaped","interposed","defensive_capture","king_safety",
 "prophylaxis","fortress","simplification","king_activity","space","outpost","open_file"
]

class PersonalityDataset(Dataset):
    def __init__(self):
        self.players = json.load(open("data/players.json"))
        self.interactions = json.load(open("data/interactions.json"))
        self.keys = list(self.interactions.keys())

        # precompute baseline vectors
        self.baselines = {}
        for p, games in self.players.items():
            vecs = [self.vec(g) for g in games]
            self.baselines[p] = np.mean(vecs, axis=0)

    def vec(self, b):
        return np.array([b.get(k,0) for k in FEATURE_KEYS], dtype=np.float32)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        p1,p2 = key.split("__")
        d = self.interactions[key][0]

        xi = self.baselines[p1]
        xj = self.baselines[p2]
        dx = np.array(d["delta_white"], dtype=np.float32)

        return torch.tensor(xi), torch.tensor(xj), torch.tensor(dx)
