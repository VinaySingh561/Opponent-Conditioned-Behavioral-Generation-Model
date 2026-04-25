import json, torch, numpy as np
from pathlib import Path
from torch.utils.data import Dataset

FEATURE_KEYS = [
 "fork","double_attack","discovered_attack","skewer","pin","xray","overload","sacrifice",
 "threat_reduced","piece_escaped","interposed","defensive_capture","king_safety",
 "prophylaxis","fortress","simplification","king_activity","space","outpost","open_file"
]

class ResultDataset(Dataset):
    def __init__(self, folder="data/normalized"):
        self.games = []
        for f in Path(folder).glob("*.json"):
            self.games += json.load(open(f))

        self.players = json.load(open("data/players.json"))
        self.interactions = json.load(open("data/interactions.json"))

    def vec(self,b):
        return np.array([b.get(k,0) for k in FEATURE_KEYS],dtype=np.float32)

    def __len__(self): return len(self.games)

    def __getitem__(self,i):
        g = self.games[i]
        A,B = g["white_player"], g["black_player"]

        Sa = np.mean([self.vec(x) for x in self.players[A]], axis=0)
        Sb = np.mean([self.vec(x) for x in self.players[B]], axis=0)

        key = f"{A}__{B}"
        if key in self.interactions:
            D = np.mean([x["delta_white"] for x in self.interactions[key]], axis=0)
        else:
            D = np.zeros(20, dtype=np.float32)

        def to_int(x):
            try: return int(x)
            except: return 0

        elo_diff = to_int(g.get("white_elo")) - to_int(g.get("black_elo"))

        y = 1 if g["result"]=="1-0" else 0

        return (
            torch.tensor(Sa, dtype=torch.float32),
            torch.tensor(Sb, dtype=torch.float32),
            torch.tensor(D,  dtype=torch.float32),
            torch.tensor([elo_diff/400], dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32)
        )
            