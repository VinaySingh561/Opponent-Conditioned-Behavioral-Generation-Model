import json, torch, numpy as np
from torch.utils.data import Dataset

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

        self.baselines = {}
        for p, games in self.players.items():
            self.baselines[p] = np.mean([self.vec(g) for g in games], axis=0)

    def vec(self,b):
        return np.array([b.get(k,0) for k in FEATURE_KEYS], dtype=np.float32)

    def __len__(self): return len(self.keys)

    def __getitem__(self,i):
        p1,p2 = self.keys[i].split("__")
        d = self.interactions[self.keys[i]][0]

        return (
            torch.tensor(self.baselines[p1],dtype=torch.float32),
            torch.tensor(self.baselines[p2],dtype=torch.float32),
            torch.tensor(d["delta_white"],dtype=torch.float32)
        )
