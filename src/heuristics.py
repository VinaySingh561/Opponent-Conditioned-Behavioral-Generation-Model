import chess

PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 1000,
}

# -------------------------------------------------
# Utilities
# -------------------------------------------------

def material_balance(board):
    s = 0
    for sq, p in board.piece_map().items():
        s += PIECE_VALUE[p.piece_type] if p.color else -PIECE_VALUE[p.piece_type]
    return s

# -------------------------------------------------
# ATTACK HEURISTICS
# -------------------------------------------------

def detect_fork(board, color):
    for sq, p in board.piece_map().items():
        if p.color == color and p.piece_type != chess.PAWN:
            targets = [
                t for t in board.attacks(sq)
                if board.piece_at(t) and board.piece_at(t).color != color
            ]
            if len(targets) >= 2:
                return True
    return False

def detect_double_attack(board, color):
    return sum(
        1 for sq in chess.SQUARES
        if board.piece_at(sq) and board.piece_at(sq).color != color
        and board.is_attacked_by(color, sq)
    )

def detect_discovered_attack(before, after, color):
    for sq in chess.SQUARES:
        if before.is_attacked_by(color, sq) is False and after.is_attacked_by(color, sq):
            return True
    return False

def detect_skewer(board, color):
    for sq, p in board.piece_map().items():
        if p.color == color and p.piece_type in [chess.ROOK, chess.BISHOP, chess.QUEEN]:
            for t in board.attacks(sq):
                if board.piece_at(t) and board.piece_at(t).color != color:
                    return True
    return False

def detect_pin(board, color):
    for sq in chess.SQUARES:
        if board.is_pinned(not color, sq):
            return True
    return False

def detect_xray(board, color):
    for sq, p in board.piece_map().items():
        if p.color == color and p.piece_type in [chess.ROOK, chess.BISHOP, chess.QUEEN]:
            for ray in board.attacks(sq):
                if board.piece_at(ray) and board.piece_at(ray).color != color:
                    return True
    return False

def detect_sacrifice(before, after, color):
    return material_balance(after) < material_balance(before)

# -------------------------------------------------
# DEFENSE HEURISTICS
# -------------------------------------------------

def detect_threat_reduction(before, after, color):
    def attacked(b):
        return sum(1 for sq in chess.SQUARES if b.piece_at(sq) and b.is_attacked_by(not color, sq))
    return attacked(after) < attacked(before)

def detect_piece_escape(before, after, f, t, color):
    return before.is_attacked_by(not color, f) and not after.is_attacked_by(not color, t)

def detect_interposition(before, after):
    return before.is_check() and not after.is_check()

def detect_defensive_capture(before, move, color):
    return before.is_capture(move) and before.is_attacked_by(not color, move.to_square)

def detect_king_safety(before, after, color):
    k = after.king(color)
    return len(after.attackers(not color, k)) < len(before.attackers(not color, k))

def detect_overload(board, color):
    for sq in chess.SQUARES:
        if board.piece_at(sq) and board.piece_at(sq).color != color:
            if len(board.attackers(color, sq)) >= 2 and len(board.attackers(not color, sq)) == 1:
                return True
    return False

def detect_prophylaxis(before, after, color):
    return detect_threat_reduction(before, after, not color)

def detect_fortress(board, color):
    pawns = sum(1 for p in board.piece_map().values() if p.piece_type == chess.PAWN and p.color == color)
    return pawns >= 5

def detect_simplification(before, after):
    return len(before.piece_map()) > len(after.piece_map())

def detect_king_activity(board, color):
    k = board.king(color)
    return k is not None and 2 <= chess.square_rank(k) <= 5

# -------------------------------------------------
# POSITIONAL HEURISTICS
# -------------------------------------------------

def space_advantage(board, color):
    center = [chess.D4, chess.E4, chess.D5, chess.E5]
    return sum(1 for c in center if board.is_attacked_by(color, c))

def detect_outpost(board, color):
    for sq, p in board.piece_map().items():
        if p.color == color and p.piece_type == chess.KNIGHT:
            return True
    return False

def detect_open_file_control(board, color):
    for f in range(8):
        if not any(board.piece_at(chess.square(f, r)) and board.piece_at(chess.square(f, r)).piece_type == chess.PAWN for r in range(8)):
            for r in range(8):
                p = board.piece_at(chess.square(f, r))
                if p and p.color == color and p.piece_type == chess.ROOK:
                    return True
    return False
