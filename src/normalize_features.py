import json
from pathlib import Path

def normalize_game(g):
    for side in ["white_behavior", "black_behavior"]:
        total = g[side].get("total_moves", 1)
        for k in g[side]:
            if k != "total_moves":
                g[side][k] = g[side][k] / total
    return g

def normalize_folder(in_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    for f in Path(in_dir).glob("*.json"):
        data = json.load(open(f))
        data = [normalize_game(g) for g in data]
        json.dump(data, open(out_dir / f.name, "w"), indent=2)
