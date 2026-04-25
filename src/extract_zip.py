# extract_zip.py
import zipfile
import tempfile
from pathlib import Path
import json
import chess.pgn
from game_processor import process_game

def extract_and_process(zip_path: str, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(tmp)

        for pgn in tmp.rglob("*.pgn"):
            games = []
            with open(pgn, "r", errors="ignore") as f:
                gid = 0
                while (g := chess.pgn.read_game(f)):
                    games.append(process_game(g, gid))
                    gid += 1

            out = out_dir / f"{pgn.stem}.json"
            json.dump(games, open(out, "w"), indent=2)
