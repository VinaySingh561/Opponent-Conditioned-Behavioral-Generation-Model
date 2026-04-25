from src.process_pgn_folder import run as process_pgns
from src.normalize_features import normalize_folder
from src.build_player_history import build_players
from src.build_interactions import build_interactions

# print("STEP 1: Extract PGNs")
# process_pgns()

print("STEP 2: Normalize")
normalize_folder("data/games", "data/normalized")

print("STEP 3: Build Player Histories")
build_players("data/normalized")

print("STEP 4: Build Interaction Histories")
build_interactions("data/normalized")

print("DATASET COMPLETE")
