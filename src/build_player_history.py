# build_player_history.py
from collections import defaultdict
import json
from pathlib import Path

def build_players(folder):
    players = defaultdict(list)

    for f in Path(folder).glob("*.json"):
        games = json.load(open(f))
        for g in games:
            players[g["white_player"]].append(g["white_behavior"])
            players[g["black_player"]].append(g["black_behavior"])

    json.dump(players, open("data/players.json","w"), indent=2)
