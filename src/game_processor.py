import chess.pgn
from src.heuristics import *
from typing import Dict, Any

def analyze_move(board_before, move):
    color = board_before.turn
    board_after = board_before.copy()
    board_after.push(move)

    return {
        "fork": detect_fork(board_after, color),
        "double_attack": detect_double_attack(board_after, color),
        "discovered_attack": detect_discovered_attack(board_before, board_after, color),
        "skewer": detect_skewer(board_after, color),
        "pin": detect_pin(board_after, color),
        "xray": detect_xray(board_after, color),
        "overload": detect_overload(board_after, color),
        "sacrifice": detect_sacrifice(board_before, board_after, color),
        "threat_reduced": detect_threat_reduction(board_before, board_after, color),
        "piece_escaped": detect_piece_escape(board_before, board_after, move.from_square, move.to_square, color),
        "interposed": detect_interposition(board_before, board_after),
        "defensive_capture": detect_defensive_capture(board_before, move, color),
        "king_safety": detect_king_safety(board_before, board_after, color),
        "prophylaxis": detect_prophylaxis(board_before, board_after, color),
        "fortress": detect_fortress(board_after, color),
        "simplification": detect_simplification(board_before, board_after),
        "king_activity": detect_king_activity(board_after, color),
        "space": space_advantage(board_after, color),
        "outpost": detect_outpost(board_after, color),
        "open_file": detect_open_file_control(board_after, color)
    }

def aggregate_moves(moves):
    agg = {k:0 for k in moves[0].keys()} if moves else {}
    for m in moves:
        for k,v in m.items():
            agg[k] += int(bool(v))
    agg["total_moves"] = len(moves)
    return agg

def process_game(game: chess.pgn.Game, game_id: int) -> Dict[str, Any]:
    board = game.board()
    white_moves, black_moves = [], []

    for move in game.mainline_moves():
        ann = analyze_move(board, move)
        if board.turn:
            white_moves.append(ann)
        else:
            black_moves.append(ann)
        board.push(move)

    return {
        "game_id": game_id,
        "white_player": game.headers.get("White"),
        "black_player": game.headers.get("Black"),
        "white_elo": game.headers.get("WhiteElo"),
        "black_elo": game.headers.get("BlackElo"),
        "eco": game.headers.get("ECO"),
        "result": game.headers.get("Result"),
        "white_behavior": aggregate_moves(white_moves),
        "black_behavior": aggregate_moves(black_moves),
    }
