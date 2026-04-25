import json
from pathlib import Path
import chess.pgn
from src.game_processor import process_game


RAW_PGN_DIR = Path("data/raw/all_players_pgn")
OUT_DIR = Path("data/games")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def run():
    for pgn_file in RAW_PGN_DIR.glob("*.pgn"):
        print(f"Processing {pgn_file.name}")
        games = []
        with open(pgn_file, errors="ignore") as f:
            gid = 0
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                if not game.headers.get("White"):
                    continue
                games.append(process_game(game, gid))
                gid += 1

        out = OUT_DIR / f"{pgn_file.stem}.json"
        json.dump(games, open(out, "w"), indent=2)

if __name__ == "__main__":
    run()
