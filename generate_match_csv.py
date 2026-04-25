import json
import csv
import torch
import numpy as np
from itertools import permutations

from src.result_model import WinPredictor
from src.personality_dataset import FEATURE_KEYS

# --------------------------------------------------
# Famous players ONLY (edit freely)
# --------------------------------------------------
FAMOUS_PLAYERS = [
    "Carlsen,Magnus",
    "Kasparov,Garry",
    "Abdusattorov,Nodirbek",
    "Anand, Viswanathan",
    "Boleslavsky, Isaak",
    "Caruana,Fabiano",
    "Gelfand,Boris",
    "Grischuk,Alexander",
    "Kramnik,Vladimir",
    "Leko,Peter",
    "Ding,Liren",
    "Erigaisi,Arjun",
    "Gukesh D",
    "Karpov, Anatoly",
    "Kasparov, Gary",
    "Firouzja,Alireza",
    "Karpov,Anatoly",
    "Fischer,Robert",
    "Nakamura, Hikaru",
    "Nepomniachtchi,I",
    "Fischer, Robert James",
    "Nimzowitsch, Aaron",
    "Karjakin, Sergei",
    "Topalov,Veselin",
    "Tal, Mihail",
    "Aronian, Levon",
    "Reshevsky, Samuel",
    "Short, Nigel",
    "Spassky,Boris",
    "Steinitz, Wilhelm",
    "Taimanov, Mark",
    "Kramnik,Vladmir",
    "Botvinnik, Mikhail",
    "Lasker, Emanuel",
    "Capablanca, Jose", 
    "Alekhine, Alexander"
    "Lasker,Emanuel"
]

# --------------------------------------------------
# Load data
# --------------------------------------------------
players = json.load(open("data/players.json"))
interactions = json.load(open("data/interactions.json"))

# Keep only players that actually exist in your data
famous = [p for p in FAMOUS_PLAYERS if p in players]

print(f"Using {len(famous)} famous players")

# --------------------------------------------------
# Load model
# --------------------------------------------------
model = WinPredictor()
model.load_state_dict(
    torch.load("data/result_predictor_transformer.pt", map_location="cpu")
)
model.eval()

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def vec(b):
    return np.array([b.get(k, 0) for k in FEATURE_KEYS], dtype=np.float32)

def mean_player_vector(player):
    return np.mean([vec(x) for x in players[player]], axis=0)

def interaction_delta(white, black):
    key = f"{white}__{black}"
    if key in interactions:
        return np.mean(
            [x["delta_white"] for x in interactions[key]],
            axis=0
        ).astype(np.float32)
    else:
        return np.zeros(20, dtype=np.float32)

# --------------------------------------------------
# Precompute vectors
# --------------------------------------------------
player_vecs = {p: mean_player_vector(p) for p in famous}

# --------------------------------------------------
# Generate CSV
# --------------------------------------------------
OUTPUT_CSV = "data/famous_player_matchups.csv"

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["white", "black", "win_prob_white"])

    with torch.no_grad():
        for white, black in permutations(famous, 2):

            Sa = player_vecs[white]
            Sb = player_vecs[black]
            D = interaction_delta(white, black)
            elo_diff = 0.0

            p = model(
                torch.tensor(Sa, dtype=torch.float32).unsqueeze(0),
                torch.tensor(Sb, dtype=torch.float32).unsqueeze(0),
                torch.tensor(D, dtype=torch.float32).unsqueeze(0),
                torch.tensor([[elo_diff / 400]], dtype=torch.float32)
            )

            win_prob = float(torch.sigmoid(p))
            writer.writerow([white, black, f"{win_prob:.4f}"])

print(f"Saved famous player matchups → {OUTPUT_CSV}")
