import json
import torch
import numpy as np
from src.result_model import WinPredictor
from src.personality_dataset import FEATURE_KEYS

WHITE = "Firouzja,Alireza"
BLACK = "Carlsen,Magnus"

players = json.load(open("data/players.json"))
interactions = json.load(open("data/interactions.json"))

model = WinPredictor()
model.load_state_dict(torch.load("data/result_predictor_transformer.pt", map_location="cpu"))
model.eval()

def vec(b):
    return np.array([b.get(k,0) for k in FEATURE_KEYS], dtype=np.float32)

Sa = np.mean([vec(x) for x in players[WHITE]], axis=0)
Sb = np.mean([vec(x) for x in players[BLACK]], axis=0)

key = f"{WHITE}__{BLACK}"
if key in interactions:
    D = np.mean([x["delta_white"] for x in interactions[key]], axis=0)
else:
    D = np.zeros(20, dtype=np.float32)

elo_diff = 0

with torch.no_grad():
    p = model(
        torch.tensor(Sa, dtype=torch.float32).unsqueeze(0),
        torch.tensor(Sb, dtype=torch.float32).unsqueeze(0),
        torch.tensor(D, dtype=torch.float32).unsqueeze(0),
        torch.tensor([[elo_diff / 400]], dtype=torch.float32)
    )


print(f"Win probability for {WHITE} vs {BLACK}: {float(torch.sigmoid(p)):.3f}")
